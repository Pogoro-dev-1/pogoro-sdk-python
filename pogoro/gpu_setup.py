"""Packages for GPU jobs.

A GPU job runs with no network, so it cannot install packages when it
starts. `Client.run` installs them first in a setup job: a CPU job on the same
image, with network limited to the package registries, that installs the
packages (for CUDA 12, with the spellings in cuda_libs.json) into a directory
and writes it, packed, as two artifacts. The GPU job waits for it (`after`),
takes the artifacts as inputs, and a shell prefix unpacks them and puts them
on PYTHONPATH, PATH and LD_LIBRARY_PATH before the command runs.

The artifacts are named from a hash of the image, architecture and packages,
so the next GPU job with the same packages reuses them and needs no setup job.

The prefix and the setup command are the same in every Pogoro SDK and the
CLI (pinned in tests/shared/gpu_setup.json).
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import cuda_libs
from .runtimes import PYPI_HOSTS, shell_quote

__all__ = ["PackageSet", "package_set", "setup_job", "add_packages", "PKGS_DIR", "PARTS", "UNPACK_PREFIX",
           "PART_BYTES", "TOTAL_BYTES"]

# Where the packages are installed in the setup job and unpacked in the GPU job.
PKGS_DIR = "/tmp/pgr-pkgs"
# The GPU job's inputs: the packed directory in at most two parts.
PARTS = ("/work/pgr-pkgs/part0", "/work/pgr-pkgs/part1")
# A job file holds at most 256 MiB, and a job takes in at most 512 MiB.
PART_BYTES = 256 << 20
TOTAL_BYTES = 512 << 20
ARTIFACT_PREFIX = "pgr-pkgs-"
# Bump when the layout of the packed directory changes, so old artifacts are not reused.
LAYOUT = 1
SETUP_CPU, SETUP_RAM_MB, SETUP_TIMEOUT_S = 2, 4096, 3600
DEFAULT_ARCH = "amd64"
# The longest command argument a job takes.
MAX_ARG_BYTES = 4096

# The setup job: install, pack, refuse a pack over the limit, split in two.
_PACK = (
    "import os, sys, tarfile\n"
    "src, out = %r, '/work/out'\n"
    "os.makedirs(src, exist_ok=True)\n"
    "os.makedirs(out, exist_ok=True)\n"
    "tmp = '/tmp/pgr-pkgs.tgz'\n"
    "with tarfile.open(tmp, 'w:gz', compresslevel=6) as t:\n"
    "    t.add(src, arcname='.')\n"
    "n = os.path.getsize(tmp)\n"
    "if n > %d:\n"
    "    sys.exit('pogoro: the packages take %%d MiB packed, over the %d MiB a job can take in; '\n"
    "             'build an image with them and run it with image=' %% (n >> 20))\n"
    "with open(tmp, 'rb') as f:\n"
    "    for i in range(2):\n"
    "        part = os.path.join(out, 'part%%d' %% i)\n"
    "        with open(part + '.tmp', 'wb') as w:\n"
    "            left = %d\n"
    "            while left:\n"
    "                b = f.read(min(left, 1 << 20))\n"
    "                if not b:\n"
    "                    break\n"
    "                w.write(b)\n"
    "                left -= len(b)\n"
    "        os.replace(part + '.tmp', part)\n"
    "print('pogoro: packages ready, %%d MiB packed' %% (n >> 20), file=sys.stderr)\n"
) % (PKGS_DIR, TOTAL_BYTES, TOTAL_BYTES >> 20, PART_BYTES)

# The GPU job: unpack the packages, then point Python, the shell and the
# loader at them. LD_LIBRARY_PATH keeps what the host set first (the GPU
# driver's libraries), then the CUDA libraries pip installed (nvidia/*/lib,
# tensorrt_libs); if no directory on it has libcuda.so.1, the first standard
# place that has it is put first.
UNPACK_PREFIX = (
    "{ mkdir -p " + PKGS_DIR + " && cat " + " ".join(PARTS) + " | tar -xzf - -C " + PKGS_DIR + " && rm -f "
    + " ".join(PARTS) + "; } || { echo 'pogoro: the packages for this GPU job could not be unpacked' >&2; exit 1; }; "
    "for d in " + PKGS_DIR + "/lib/python3*/site-packages " + PKGS_DIR + "/lib/python3*/dist-packages "
    + PKGS_DIR + "/local/lib/python3*/dist-packages; do [ -d \"$d\" ] || continue; "
    "PYTHONPATH=\"$d${PYTHONPATH:+:$PYTHONPATH}\"; "
    "for l in \"$d\"/nvidia/*/lib \"$d\"/tensorrt_libs; do "
    "[ -d \"$l\" ] && LD_LIBRARY_PATH=\"${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$l\"; done; done; "
    "[ -d " + PKGS_DIR + "/bin ] && PATH=\"" + PKGS_DIR + "/bin:$PATH\"; "
    "c=; for l in $(printf '%s' \"$LD_LIBRARY_PATH\" | tr ':' ' '); do [ -e \"$l/libcuda.so.1\" ] && c=1; done; "
    "[ -n \"$c\" ] || for l in /usr/lib/wsl/lib /usr/local/nvidia/lib64 /usr/local/nvidia/lib; do "
    "if [ -e \"$l/libcuda.so.1\" ]; then LD_LIBRARY_PATH=\"$l${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\"; break; fi; done; "
    "export PYTHONPATH PATH LD_LIBRARY_PATH; ")


@dataclass(frozen=True)
class PackageSet:
    """The packages a GPU job needs installed, and where they come from."""
    image: str
    arch: str
    packages: Tuple[str, ...]
    index_urls: Tuple[str, ...] = ()
    hosts: Tuple[str, ...] = ()
    build_isolation: bool = True
    env: Tuple[Tuple[str, str], ...] = ()

    @property
    def key(self) -> str:
        raw = json.dumps({"layout": LAYOUT, "image": self.image, "arch": self.arch, "packages": sorted(self.packages),
                          "index_urls": sorted(self.index_urls), "build_isolation": self.build_isolation},
                         sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    @property
    def artifacts(self) -> Tuple[str, str]:
        return (f"{ARTIFACT_PREFIX}{self.key}-0", f"{ARTIFACT_PREFIX}{self.key}-1")


def package_set(image: str, packages: Optional[Sequence[str]], libs: Sequence["cuda_libs.Library"], *,
                known_image: bool, arch: Optional[str] = None) -> Optional[PackageSet]:
    """What a GPU job on `image` needs installed: `packages` in their CUDA 12
    spelling, plus, on a runtime image (`known_image`), the GPU packages of the
    detected libraries the image does not have. None when there is nothing."""
    user = [cuda_libs.gpu_spec(p) for p in (packages or [])]
    have = set(cuda_libs.image_packages(image)) if known_image else set()
    pkgs = list(user)
    used: List[cuda_libs.Library] = []
    for lib in libs:
        raw = lib.raw
        patterns = list(raw.get("packages") or []) + list(raw.get("replace") or []) + list(raw.get("uses") or [])
        listed = [p for p in (packages or []) if any(cuda_libs._matches(p, pat) for pat in patterns)] or \
            [p for p in user if any(cuda_libs._matches(p, g) for g in lib.gpu_packages)]
        if listed:
            used.append(lib)
            continue
        if not known_image or lib.id in have or not lib.gpu_packages:
            continue
        if all(cuda_libs._split_spec(g)[0].lower() in have for g in lib.gpu_packages):
            continue
        used.append(lib)
        pkgs += [g for g in lib.gpu_packages if g not in pkgs]
    if not pkgs:
        return None
    urls, hosts, env = [], list(PYPI_HOSTS), {}
    isolation = True
    for lib in used:
        if lib.index_url and lib.index_url not in urls:
            urls.append(lib.index_url)
        for h in list(lib.hosts) + ([urllib.parse.urlsplit(lib.index_url).hostname or ""] if lib.index_url else []):
            if h and h not in hosts:
                hosts.append(h)
        env.update(lib.env)
        isolation = isolation and lib.build_isolation
    return PackageSet(image=image, arch=arch or DEFAULT_ARCH, packages=tuple(pkgs), index_urls=tuple(urls),
                      hosts=tuple(hosts), build_isolation=isolation, env=tuple(sorted(env.items())))


def setup_command(ps: PackageSet) -> str:
    """The setup job's shell line."""
    line = ("python -m pip install --quiet --disable-pip-version-check --no-input --root-user-action=ignore "
            "--prefix " + shell_quote(PKGS_DIR))
    for url in ps.index_urls:
        line += " --extra-index-url " + shell_quote(url)
    if not ps.build_isolation:
        line += " --no-build-isolation"
    line += " -- " + " ".join(shell_quote(p) for p in ps.packages) + " 1>&2"
    return "set -e; " + line + "; python -c " + shell_quote(_PACK)


def setup_job(ps: PackageSet, project_id: str) -> Dict[str, Any]:
    """The POST /v1/jobs body of the setup job."""
    line = setup_command(ps)
    if len(line.encode()) > MAX_ARG_BYTES:
        raise ValueError(f"{len(ps.packages)} packages are too many to install for one GPU job; "
                         "build an image with them and run it with image=")
    return {"image": ps.image, "command": ["sh", "-c", line], "cpu": SETUP_CPU,
            "ram_mb": SETUP_RAM_MB, "timeout_s": SETUP_TIMEOUT_S, "arch": ps.arch, "network": "egress-allowlist",
            "egress_allow": list(ps.hosts), "project_id": project_id,
            "outputs": [{"path": "/work/out/part0", "artifact": ps.artifacts[0]},
                        {"path": "/work/out/part1", "artifact": ps.artifacts[1]}]}


def add_packages(body: Dict[str, Any], ps: PackageSet, project_id: str, after: Optional[str] = None) -> Dict[str, Any]:
    """The GPU job's body with the packages as inputs, unpacked before its
    command runs, and (when a setup job builds them) waiting for it."""
    out = dict(body)
    if out.get("project_id") not in (None, project_id):
        raise ValueError("the job's project_id and the packages' project differ")
    out["project_id"] = project_id
    out["inputs"] = list(out.get("inputs") or []) + [{"artifact": a, "path": p} for a, p in zip(ps.artifacts, PARTS)]
    if after:
        out["after"] = list(out.get("after") or []) + [after]
    argv = list(out["command"])
    if len(argv) == 3 and argv[:2] == ["sh", "-c"]:
        line = argv[2]
    else:
        line = "exec " + " ".join(shell_quote(a) for a in argv)
    out["command"] = ["sh", "-c", UNPACK_PREFIX + line]
    if ps.env:
        env = dict(ps.env)
        env.update(out.get("env") or {})
        out["env"] = env
    return out
