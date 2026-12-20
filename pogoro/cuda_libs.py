"""CUDA-native libraries: find the ones a job uses, and how each one runs.

    from pogoro import cuda_libs
    for lib in cuda_libs.detect("python train.py", {"train.py": source}, ["cupy"]):
        print(lib.id, lib.cpu, lib.found)

The table is data, in `cuda_libs.json` beside this file (a copy is in
tests/shared for the other SDKs). Each library says how it runs without a
GPU (`cpu`):

* "standin": the CUDA fallback (`pogoro.accel`) gives it a CPU stand-in,
* "native": the library runs on CPUs by itself,
* "none": it needs a real GPU,

and what a GPU job installs for it (`gpu_packages`, `index_url`): GPU jobs
have no network, so `Client.run` installs them in a setup job first.
"""

from __future__ import annotations

import fnmatch
import json
import os
import pathlib
import posixpath
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = ["Library", "table", "detect", "gpu_spec", "image_packages", "MAX_TEXTS", "MAX_TEXT_BYTES"]

# How much of the job's files detection reads, as Auto in the desktop app:
# at most 16 source files, and the first 64 KiB of each.
MAX_TEXTS = 16
MAX_TEXT_BYTES = 64 << 10

_SOURCE_EXT = (".py", ".pyx", ".pyi", ".ipynb", ".sh", ".bash", ".cfg", ".toml", ".yaml", ".yml", ".json", ".txt",
               ".cu", ".cuh", ".cpp", ".cc", ".h")
_WORD_SEPS = set(" \t\n\r;&|()<>'\"`")


@dataclass(frozen=True)
class Library:
    """One table entry, and (from `detect`) what in the job named it."""
    id: str
    title: str
    cpu: str
    standin: str = ""
    gpu_packages: Tuple[str, ...] = ()
    index_url: str = ""
    hosts: Tuple[str, ...] = ()
    env: Dict[str, str] = field(default_factory=dict)
    build_isolation: bool = True
    note: str = ""
    # What named it: "import cupy", "package cupy-cuda12x", "file k.cu", ...
    found: Tuple[str, ...] = ()
    # True when what named it means CUDA (a CUDA-only import, package, file,
    # command or call), not just a library that also runs on CPUs.
    cuda: bool = False
    raw: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def needs_gpu(self) -> bool:
        return self.cpu == "none"


_TABLE: Optional[Dict[str, Any]] = None


def _load() -> Dict[str, Any]:
    global _TABLE
    if _TABLE is None:
        _TABLE = json.loads(pathlib.Path(__file__).with_name("cuda_libs.json").read_text())
    return _TABLE


def _lib(entry: Mapping[str, Any], found: Sequence[str] = (), cuda: bool = False) -> Library:
    gpu = entry.get("gpu") or {}
    return Library(id=entry["id"], title=entry["title"], cpu=entry["cpu"], standin=entry.get("standin", ""),
                   gpu_packages=tuple(gpu.get("packages") or ()), index_url=gpu.get("index_url", ""),
                   hosts=tuple(gpu.get("hosts") or ()), env=dict(gpu.get("env") or {}),
                   build_isolation=bool(gpu.get("build_isolation", True)), note=gpu.get("note", ""),
                   found=tuple(found), cuda=cuda, raw=dict(entry))


def table() -> List[Library]:
    """Every library in the table, in order."""
    return [_lib(e) for e in _load()["libraries"]]


def image_packages(image: str) -> List[str]:
    """What a runtime image already has, by table id or package name ([] for an
    image the table does not know)."""
    return list((_load().get("images") or {}).get(image) or [])


# -- reading the job ---------------------------------------------------------

def _norm(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(".", "-")


def _split_spec(spec: str) -> Tuple[str, List[str], str]:
    """(name, extras, rest) of a requirement such as "jax[cuda12]>=0.4"."""
    s = spec.strip()
    cut = len(s)
    for i, ch in enumerate(s):
        if ch in "<>=!~[; @":
            cut = i
            break
    name, rest = s[:cut], s[cut:]
    extras: List[str] = []
    if rest.startswith("["):
        end = rest.find("]")
        if end > 0:
            extras = [_norm(x) for x in rest[1:end].split(",") if x.strip()]
            rest = rest[end + 1:]
    return name.strip(), extras, rest


def _matches(spec: str, pattern: str) -> bool:
    name, extras, _ = _split_spec(spec)
    pname, pextras, _ = _split_spec(pattern)
    if not fnmatch.fnmatchcase(_norm(name), _norm(pname)):
        return False
    return all(any(fnmatch.fnmatchcase(e, p) for e in extras) for p in pextras)


def _imports(text: str) -> List[str]:
    """Dotted module names a Python source imports (`from a.b import c` gives
    a.b and a.b.c)."""
    out: List[str] = []
    for stmt in text.replace(";", "\n").split("\n"):
        stmt = stmt.strip()
        if stmt.startswith("import "):
            for part in stmt[len("import "):].split(","):
                name = part.strip().split(" ")[0]
                if _dotted(name):
                    out.append(name)
        elif stmt.startswith("from "):
            words = stmt[len("from "):].replace("(", " ").replace(")", " ").split()
            if len(words) >= 3 and words[1] == "import" and _dotted(words[0]):
                out.append(words[0])
                for part in " ".join(words[2:]).split(","):
                    sub = part.strip().split(" ")[0]
                    if sub and sub != "*" and sub.isidentifier():
                        out.append(words[0] + "." + sub)
    return out


def _dotted(name: str) -> bool:
    return bool(name) and all(p.isidentifier() for p in name.split("."))


def _words(line: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    for ch in line:
        if ch in _WORD_SEPS:
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def _requirements(text: str) -> List[str]:
    out = []
    for line in text.split("\n"):
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith(("#", "-")):
            out.append(line)
    return out


def _read_files(files: Union[Mapping[str, str], Iterable[str], None]) -> Tuple[List[str], Dict[str, str]]:
    """(every path, {path: text}) with at most MAX_TEXTS texts of MAX_TEXT_BYTES each."""
    if files is None:
        return [], {}
    if isinstance(files, Mapping):
        paths = sorted(str(p) for p in files)
        texts: Dict[str, str] = {}
        for p in paths:
            text = files[p]
            if isinstance(text, str) and len(texts) < MAX_TEXTS:
                texts[p] = text[:MAX_TEXT_BYTES]
        return paths, texts
    paths = sorted(str(p) for p in files)
    texts = {}
    for p in paths:
        if len(texts) >= MAX_TEXTS:
            break
        base = posixpath.basename(p.replace(os.sep, "/")).lower()
        if not (base.endswith(_SOURCE_EXT) or base.startswith("requirements")):
            continue
        try:
            with open(p, "rb") as f:
                texts[p] = f.read(MAX_TEXT_BYTES).decode("utf-8", "replace")
        except OSError:
            continue
    return paths, texts


def detect(command: Union[str, Sequence[str], None] = "", files: Union[Mapping[str, str], Iterable[str], None] = None,
           requirements: Optional[Sequence[str]] = None) -> List[Library]:
    """The table's libraries a job uses, in table order.

    `command` is the job's command (a shell line or argv). `files` is either
    {path: source text} (as `sources=` in `run`) or paths to read here; at
    most MAX_TEXTS files and MAX_TEXT_BYTES of each are read. Python files are
    read for imports and calls, requirements*.txt for packages, and every
    path is matched against file patterns such as *.cu. `requirements` are
    package specs (`packages=` in `run`)."""
    if command is None:
        line = ""
    elif isinstance(command, str):
        line = command
    else:
        line = " ".join(str(a) for a in command)
    paths, texts = _read_files(files)
    mods: List[str] = _imports(line.replace("'", "\n").replace('"', "\n"))
    pkgs: List[str] = [str(p) for p in (requirements or [])]
    scan = [line]
    for p, text in sorted(texts.items()):
        base = posixpath.basename(p.replace(os.sep, "/")).lower()
        if base.startswith("requirements") and base.endswith(".txt"):
            pkgs += _requirements(text)
            continue
        if base.endswith(".ipynb"):
            text = _notebook_code(text)
        if base.endswith((".py", ".pyx", ".ipynb")):
            mods += _imports(text)
        scan.append(text)
    words = {posixpath.basename(w) for w in _words(line)}
    bases = [posixpath.basename(p.replace(os.sep, "/")) for p in paths]
    out = []
    for entry in _load()["libraries"]:
        found: List[str] = []
        cuda = False
        for m in entry.get("imports") or ():
            hit = next((x for x in mods if x == m or x.startswith(m + ".")), None)
            if hit:
                found.append("import " + m)
                cuda = True
        for pattern in entry.get("packages") or ():
            hit = next((s for s in pkgs if _matches(s, pattern)), None)
            if hit:
                found.append("package " + _split_spec(hit)[0])
                cuda = True
        for pattern in entry.get("files") or ():
            hit = next((b for b in bases if fnmatch.fnmatch(b.lower(), pattern)), None)
            if hit:
                found.append("file " + hit)
                cuda = True
        for word in entry.get("commands") or ():
            if word in words:
                found.append("command " + word)
                cuda = True
        for marker in entry.get("markers") or ():
            if any(marker in t for t in scan):
                found.append("uses " + marker)
                cuda = True
        for m in entry.get("uses") or ():
            if any(x == m or x.startswith(m + ".") for x in mods):
                found.append("import " + m)
            elif any(_matches(s, m) for s in pkgs):
                found.append("package " + m)
        if found:
            out.append(_lib(entry, _dedupe(found), cuda))
    return out


def _notebook_code(text: str) -> str:
    """The code cells of a notebook (the text itself when it is not JSON, as
    when only its start was read)."""
    try:
        cells = json.loads(text).get("cells") or []
    except (ValueError, AttributeError):
        return text.replace("\\n", "\n").replace('"', "\n")
    out = []
    for cell in cells:
        if isinstance(cell, dict) and cell.get("cell_type") == "code":
            src = cell.get("source") or ""
            out.append(src if isinstance(src, str) else "".join(str(x) for x in src))
    return "\n".join(out)


def _dedupe(items: List[str]) -> List[str]:
    seen, out = set(), []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def gpu_spec(spec: str) -> str:
    """A package spec as a GPU job installs it: a CPU-only spelling becomes
    the library's CUDA 12 one with the same version ("cupy==13.3" gives
    "cupy-cuda12x==13.3", "onnxruntime" gives "onnxruntime-gpu"); others are
    kept."""
    for entry in _load()["libraries"]:
        gpu = (entry.get("gpu") or {}).get("packages") or []
        if not gpu:
            continue
        if any(_matches(spec, p) for p in entry.get("replace") or ()):
            main = gpu[0]
            if _norm(_split_spec(spec)[0]) == _norm(_split_spec(main)[0]) and _split_spec(spec)[1]:
                return spec  # the CUDA spelling already, with its own extras
            return str(main) + _split_spec(spec)[2]
    return spec


def needs_gpu(libs: Iterable[Library]) -> List[Library]:
    """The libraries that need a real GPU (cpu "none")."""
    return [lib for lib in libs if lib.needs_gpu]
