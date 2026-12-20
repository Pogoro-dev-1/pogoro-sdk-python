"""Ready-made runtimes, so a job needs no container image name.

A runtime is a pinned public image plus what it takes to install packages in
it. `client.run("python train.py", runtime="pytorch")` picks the image, the
GPU class and the network settings for you; `image=` is still there for your
own image.

The same table, with the same ids, is in the Node and Rust SDKs.

Packages are installed when the job starts, from the public registry, so a job
with `packages=` gets network access limited to that registry's hosts. GPU jobs
run with no network at all, so `build_job` refuses packages for them;
`Client.run` installs them first with a setup job (see `pogoro.gpu_setup`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

__all__ = [
    "Runtime",
    "RUNTIMES",
    "GPU_CLASSES",
    "get_runtime",
    "runtime_ids",
    "build_job",
    "shell_quote",
    "accel_env",
]

PYPI_HOSTS = ("pypi.org", "files.pythonhosted.org")
NPM_HOSTS = ("registry.npmjs.org",)

_INSTALLER_HOSTS = {"pip": PYPI_HOSTS, "npm": NPM_HOSTS}

# The coordinator's GPU classes. A GPU job runs with network "none" only.
GPU_CLASSES = ("gpu.s", "gpu.m", "gpu.l")

# Where the CUDA fallback (pogoro/accel.py) is written in the job, and the shell
# that writes it there. It runs before the command, puts the file first on
# PYTHONPATH as sitecustomize.py (so every Python the job starts loads it) and
# never stops the job: without it the program runs as it would have.
ACCEL_DIR = "/tmp/pgr-accel"
_ACCEL_PREFIX = (
    "{ mkdir -p " + ACCEL_DIR + " && printf '%s' \"$PGR_ACCEL_SHIM\" | base64 -d | gunzip > "
    + ACCEL_DIR + "/sitecustomize.py && export PYTHONPATH=\"" + ACCEL_DIR
    + "${PYTHONPATH:+:$PYTHONPATH}\"; } || echo 'pogoro: the CUDA fallback could not be installed' >&2; "
    "unset PGR_ACCEL_SHIM; ")


@dataclass(frozen=True)
class Runtime:
    id: str
    title: str
    image: str
    # "pip", "npm" or "" (no package installs).
    installer: str = ""
    # Registry hosts the installer needs.
    hosts: Tuple[str, ...] = ()
    # Packages every job on this runtime installs before the command.
    packages: Tuple[str, ...] = ()
    # The job class the runtime needs by default ("" = the coordinator default).
    job_class: str = ""

    @property
    def gpu(self) -> bool:
        return self.job_class in GPU_CLASSES


# Every image is pinned to a version, so the same runtime means the same tools.
# The coordinator scans each image when a job uses it and refuses one with a
# critical vulnerability; a runtime whose image is refused fails at submit with
# the coordinator's reason.
_TABLE: List[Runtime] = [
    Runtime("python", "Python 3.13", "python:3.13-slim", "pip", PYPI_HOSTS),
    Runtime("python-3.12", "Python 3.12", "python:3.12-slim", "pip", PYPI_HOSTS),
    Runtime("python-3.13", "Python 3.13", "python:3.13-slim", "pip", PYPI_HOSTS),
    Runtime("datascience", "Python 3.13 with NumPy, pandas, SciPy, scikit-learn and Matplotlib",
            "python:3.13-slim", "pip", PYPI_HOSTS,
            packages=("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")),
    Runtime("node", "Node.js 22", "node:22-slim", "npm", NPM_HOSTS),
    Runtime("ubuntu", "Ubuntu 24.04", "ubuntu:24.04"),
    Runtime("cuda", "CUDA 12.6 runtime on Ubuntu 24.04 (GPU)", "nvidia/cuda:12.6.3-runtime-ubuntu24.04",
            job_class="gpu.s"),
    Runtime("pytorch", "PyTorch 2.14 with CUDA 12.6 and NumPy (GPU)", "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime",
            job_class="gpu.s"),
    # The same image on CPUs, so GPU code finds the same torch; with
    # emulate_gpu=True its CUDA calls run on the CPU. Unlike a GPU job, it can
    # install packages.
    Runtime("pytorch-cpu", "PyTorch 2.14 and NumPy on CPUs (CUDA code runs through the CPU fallback)",
            "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime", "pip", PYPI_HOSTS),
]
RUNTIMES: Dict[str, Runtime] = {r.id: r for r in _TABLE}


def runtime_ids() -> List[str]:
    return [r.id for r in _TABLE]


def get_runtime(runtime_id: str) -> Runtime:
    try:
        return RUNTIMES[runtime_id]
    except KeyError:
        raise ValueError(f"unknown runtime {runtime_id!r}; choose one of {', '.join(runtime_ids())}, "
                         "or pass image= for your own image") from None


def shell_quote(s: str) -> str:
    """POSIX single-quote quoting (shlex.quote without its bare-word shortcut, so
    every SDK quotes the same way)."""
    return "'" + s.replace("'", "'\"'\"'") + "'"


def _gpu_class(gpu: Union[bool, str, None]) -> str:
    if gpu is None or gpu is False:
        return ""
    if gpu is True:
        return "gpu.s"
    g = str(gpu).strip().lower()
    g = g if g.startswith("gpu.") else "gpu." + g
    if g not in GPU_CLASSES:
        raise ValueError(f"gpu must be True or one of s, m, l (got {gpu!r})")
    return g


def _check_package(p: Any) -> str:
    if not isinstance(p, str) or not p.strip():
        raise ValueError("each package must be a non-empty string")
    name = p.strip()
    # A leading dash would be read as an installer option (e.g. --index-url), which
    # could send the install to another registry. Spaces would split one entry in two.
    if name.startswith("-") or any(c.isspace() or c == "\x00" for c in name):
        raise ValueError(f"{name!r} is not a package name; pass one package (with an optional version) per entry")
    return name


def _argv(command: Union[str, Sequence[str]]) -> Tuple[List[str], Optional[str]]:
    """The job's argv, and the shell line when the command was given as one string."""
    if isinstance(command, str):
        if not command.strip():
            raise ValueError("command is empty")
        return ["sh", "-c", command], command
    argv = list(command)
    if not argv:
        raise ValueError("command is empty")
    for a in argv:
        if not isinstance(a, str):
            raise TypeError("command must be a string or a list of strings")
    return argv, None


def accel_shim() -> str:
    """The CUDA fallback as the job receives it: pogoro/accel.py, gzipped
    (fixed timestamp and OS byte, so the same bytes every time and on every
    Python version) and base64-encoded."""
    import base64
    import gzip
    import pathlib
    src = (pathlib.Path(__file__).with_name("accel.py")).read_bytes()
    packed = bytearray(gzip.compress(src, compresslevel=9, mtime=0))
    packed[9] = 255  # the header's OS byte ("unknown"): Python 3.13 writes 255, older versions 3
    return base64.b64encode(bytes(packed)).decode()


def accel_env() -> Dict[str, str]:
    """The job environment that turns the CUDA fallback on."""
    return {"PGR_ACCEL": "auto", "PGR_ACCEL_SHIM": accel_shim()}


def _install_line(installer: str, packages: Sequence[str]) -> str:
    quoted = " ".join(shell_quote(p) for p in packages)
    if installer == "pip":
        # Output goes to stderr so it shows in the logs without mixing into the program's stdout.
        return ("python -m pip install --quiet --disable-pip-version-check --no-input "
                "--root-user-action=ignore -- " + quoted + " 1>&2")
    if installer == "npm":
        # Installed under / so every script path finds /node_modules (CommonJS and ESM).
        return "npm install --prefix / --no-save --no-audit --no-fund --no-update-notifier --loglevel=error -- " + quoted + " 1>&2"
    raise ValueError("this runtime cannot install packages")


def build_job(command: Union[str, Sequence[str]], *, runtime: Optional[str] = None, image: Optional[str] = None,
              packages: Optional[Sequence[str]] = None, gpu: Union[bool, str, None] = None,
              installer: Optional[str] = None, default_runtime: str = "python", options: Optional[Dict[str, Any]] = None,
              emulate_gpu: bool = False) -> Tuple[str, List[str], Dict[str, Any]]:
    """Turn a friendly request into (image, argv, submit options).

    `options` are the other SubmitJobRequest fields (wire names, so `class`, not
    `job_class`). `installer` ("pip" or "npm") lets `packages` work with your own
    image. `emulate_gpu=True` runs on CPUs with the CUDA fallback, so code
    written for a GPU runs there (the `pytorch-cpu` runtime unless you name
    one). The result is what
    POST /v1/jobs takes. Nothing is sent.
    """
    opts = dict(options or {})
    if runtime is not None and image is not None:
        raise ValueError("pass runtime or image, not both")
    pkgs = [_check_package(p) for p in (packages or [])]
    gclass = _gpu_class(gpu)
    fallback = bool(emulate_gpu)
    if fallback:
        if gclass or opts.get("class") in GPU_CLASSES:
            raise ValueError("emulate_gpu runs on CPUs; leave out gpu= and the GPU job_class")
        if runtime is not None and runtime in RUNTIMES and RUNTIMES[runtime].gpu:
            runtime = "pytorch-cpu" if runtime == "pytorch" else None
            if runtime is None:
                raise ValueError("the cuda runtime needs a GPU; with emulate_gpu use pytorch-cpu or your own image")
        if runtime is None and image is None and default_runtime.startswith("python"):
            runtime = "pytorch-cpu"
    explicit_class = opts.get("class")
    if gclass and explicit_class and explicit_class != gclass:
        raise ValueError(f"gpu={gpu!r} asks for {gclass} but job_class is {explicit_class!r}; pass one of them")
    if gclass and (opts.get("cpu") is not None or opts.get("ram_mb") is not None):
        raise ValueError("a GPU job takes its size from its class; leave out cpu and ram_mb")

    rt: Optional[Runtime] = None
    if image is None:
        if runtime is None:
            runtime = "pytorch" if gclass and default_runtime.startswith("python") else (
                "cuda" if gclass else default_runtime)
        rt = get_runtime(runtime)
        image = rt.image
    elif not isinstance(image, str) or not image.strip():
        raise ValueError("image must be a non-empty string")
    if installer is not None:
        if installer not in _INSTALLER_HOSTS:
            raise ValueError(f"installer must be one of {', '.join(_INSTALLER_HOSTS)}")
        if rt is not None:
            raise ValueError("installer= goes with image=; a runtime already knows its installer")
        rt = Runtime("custom", image, image, installer, _INSTALLER_HOSTS[installer])

    sized = opts.get("cpu") is not None or opts.get("ram_mb") is not None
    if gclass:
        opts["class"] = gclass
    elif rt is not None and rt.job_class and not explicit_class and not sized:
        opts["class"] = rt.job_class
    is_gpu = opts.get("class") in GPU_CLASSES

    argv, line = _argv(command)
    all_pkgs = list(rt.packages if rt else ()) + [p for p in pkgs if p not in (rt.packages if rt else ())]
    if all_pkgs:
        if rt is None:
            raise ValueError("packages= needs a runtime (python, node, ...); with your own image, pass "
                             "installer='pip' or 'npm', or install the packages in the image")
        if is_gpu:
            raise ValueError("GPU jobs run with no network, so packages cannot be installed when they start; "
                             "use runtime='pytorch' (torch and numpy included) or an image with your packages")
        if not rt.installer:
            raise ValueError(f"the {rt.id} runtime cannot install packages; use your own image")
        network = opts.get("network")
        if network not in (None, "egress-allowlist"):
            raise ValueError(f"packages are installed from {', '.join(rt.hosts)}, which needs "
                             f"network='egress-allowlist' (got {network!r})")
        opts["network"] = "egress-allowlist"
        allow = list(opts.get("egress_allow") or [])
        for h in rt.hosts:
            if h not in allow:
                allow.append(h)
        opts["egress_allow"] = allow
    if all_pkgs or fallback:
        rest = line if line is not None else "exec " + " ".join(shell_quote(a) for a in argv)
        if all_pkgs:
            assert rt is not None  # checked above: packages need a runtime
            rest = _install_line(rt.installer, all_pkgs) + " && " + rest
        if fallback:
            rest = _ACCEL_PREFIX + rest
            env = dict(opts.get("env") or {})
            env.update(accel_env())
            opts["env"] = env
        argv = ["sh", "-c", rest]
    if is_gpu and opts.get("network") not in (None, "none"):
        raise ValueError("GPU jobs run with network 'none' only")
    return image, argv, opts
