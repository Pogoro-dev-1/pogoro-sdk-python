"""Install in the job the same packages, at the same versions, as here.

`packages="auto"` on `run`, `invoke`, `run_many` and `pogoro.function` finds
the packages the code imports and pins each one to the version installed on
this machine:

    pogoro.invoke("python fit.py", packages="auto", sources={"fit.py": src})

    @pogoro.function(packages="auto")
    def fit(x): ...

`packages="requirements.txt"` (or a `pyproject.toml`, `pylock.toml` or
`uv.lock`) reads the list from that file instead.

What "the code" is: the command and `sources=` for a job; for a function, its
source and, when it is shipped with cloudpickle, every module the pickled call
refers to. The standard library, packages the runtime image already has, and
modules that are not installed packages (your own files) are left out.
Everything here uses only the standard library.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
import os
import pickletools
import re
import sys
import sysconfig
import warnings
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from . import cuda_libs as _cuda_libs

__all__ = ["AUTO", "for_modules", "for_code", "from_file", "resolve", "modules_in_source", "modules_in_pickle",
           "local_modules"]

AUTO = "auto"

# Never pinned: this SDK (the job does not need it) and the installer's own tools.
_LEAVE_OUT = frozenset({"pogoro", "pip", "setuptools", "wheel"})
# A file name that `packages=` reads instead of scanning code.
_FILE_RE = re.compile(r"(^|[/\\])(requirements[^/\\]*\.txt|pyproject\.toml|pylock(\.[^/\\]+)?\.toml|uv\.lock)$")


def is_file_spec(value: str) -> bool:
    """True when `packages=` names a requirements, pyproject or lock file."""
    return bool(_FILE_RE.search(value))


# -- what the code imports -------------------------------------------------------

def modules_in_source(text: str) -> List[str]:
    """Top-level module names a Python source imports, in order, once each."""
    out: List[str] = []
    for name in _cuda_libs._imports(text):
        top = name.split(".")[0]
        if top not in out:
            out.append(top)
    return out


def modules_in_pickle(data: bytes) -> List[str]:
    """Top-level modules a pickle refers to: the module of every global it
    loads, and module names passed as strings (cloudpickle ships a function's
    imported modules that way). Only modules imported here count."""
    found: List[str] = []
    strings: List[Optional[str]] = []
    memo: Dict[int, Optional[str]] = {}

    def add(name: Optional[str]) -> None:
        if name:
            top = name.split(".")[0]
            if top and top not in found and not top.startswith("_") and top in sys.modules:
                found.append(top)

    try:
        for op, arg, _pos in pickletools.genops(data):
            name = op.name
            if name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"):
                strings.append(str(arg))
                if _dotted(str(arg)):
                    add(str(arg))
            elif name == "MEMOIZE":
                memo[len(memo)] = strings[-1] if strings else None
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                memo[int(str(arg))] = strings[-1] if strings else None
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                strings.append(memo.get(int(str(arg))))
            elif name == "GLOBAL":
                add(str(arg).split(" ")[0])
            elif name == "STACK_GLOBAL":
                if len(strings) >= 2:
                    add(strings[-2])
            elif name not in ("FRAME", "PROTO"):
                strings.append(None)  # something else on the stack: not a module name
    except ValueError:
        pass  # not a pickle, or a truncated one: keep what was read
    return found


def _dotted(name: str) -> bool:
    return bool(name) and len(name) < 200 and all(p.isidentifier() for p in name.split("."))


# -- which installed package gives each module ----------------------------------

_index: Optional[Dict[str, List[str]]] = None


def _module_index() -> Dict[str, List[str]]:
    """{top-level module: [distribution names]} for everything installed here."""
    global _index
    if _index is not None:
        return _index
    index: Dict[str, List[str]] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name:
            continue
        tops: Set[str] = set()
        declared = dist.read_text("top_level.txt")
        if declared:
            tops.update(t.strip().replace("/", ".").split(".")[0] for t in declared.split() if t.strip())
        else:
            for f in dist.files or ():
                parts = f.parts
                if not parts or parts[0].endswith((".dist-info", ".egg-info", ".data")) or parts[0] == "..":
                    continue
                if len(parts) > 1:
                    tops.add(parts[0])
                elif f.suffix in (".py", ".so", ".pyd"):
                    tops.add(parts[0].split(".")[0])
        for top in tops:
            if top.isidentifier():
                index.setdefault(top, [])
                if name not in index[top]:
                    index[top].append(name)
    _index = index
    return index


def _stdlib() -> FrozenSet[str]:
    names = getattr(sys, "stdlib_module_names", None)  # Python 3.10+
    if names is not None:
        return frozenset(names) | frozenset(sys.builtin_module_names)
    # Python 3.9: what is in the interpreter's own library folder.
    out = set(sys.builtin_module_names)
    lib = sysconfig.get_paths()["stdlib"]
    try:
        for entry in os.listdir(lib):
            if entry == "site-packages":
                continue
            base = entry.split(".")[0]
            if base.isidentifier() and (entry.endswith(".py") or os.path.isdir(os.path.join(lib, entry))):
                out.add(base)
        for entry in os.listdir(os.path.join(lib, "lib-dynload")):
            out.add(entry.split(".")[0])
    except OSError:
        pass
    return frozenset(out)


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _public_version(version: str) -> str:
    """The version PyPI knows: a local label (2.5.0+cpu) is dropped."""
    return version.split("+", 1)[0]


def _local_install(dist: Any) -> str:
    """Why a distribution cannot come from PyPI ("" when it can)."""
    raw = dist.read_text("direct_url.json")
    if not raw:
        return ""
    try:
        info = json.loads(raw)
    except ValueError:
        return ""
    if "dir_info" in info:
        return "installed from a local folder"
    if "vcs_info" in info:
        return "installed from version control"
    url = str(info.get("url", ""))
    if url.startswith("file:"):
        return "installed from a local file"
    return ""


def for_modules(modules: Iterable[str], *, skip: Iterable[str] = ()) -> List[str]:
    """`name==version` for each installed package that gives one of `modules`,
    at the version installed here. The standard library, modules no installed
    package gives, and packages named in `skip` (by package name) are left out.
    A package installed from a local folder or version control is left out
    with a warning, since the job installs from PyPI."""
    stdlib = _stdlib()
    index = _module_index()
    leave_out = {_norm(s) for s in skip} | _LEAVE_OUT
    pins: Dict[str, str] = {}
    for module in modules:
        top = module.split(".")[0]
        if not top or top in stdlib:
            continue
        for dist_name in index.get(top, ()):
            key = _norm(dist_name)
            if key in leave_out or key in pins:
                continue
            try:
                dist = metadata.distribution(dist_name)
            except metadata.PackageNotFoundError:
                continue
            why = _local_install(dist)
            if why:
                warnings.warn(f"pogoro: not installing {dist_name} in the job ({why}); "
                              "publish it or list what the job needs in packages=", stacklevel=3)
                leave_out.add(key)
                continue
            pins[key] = f"{dist_name}=={_public_version(dist.version)}"
    return [pins[k] for k in sorted(pins)]


def for_code(command: Any = "", sources: Optional[Mapping[str, str]] = None, *,
             image: Optional[str] = None, extra_modules: Iterable[str] = ()) -> List[str]:
    """The pinned packages for a job: what `command` and `sources` import (plus
    `extra_modules`), less what `image` already has."""
    line = command if isinstance(command, str) else " ".join(str(a) for a in (command or ()))
    mods = modules_in_source(line.replace("'", "\n").replace('"', "\n").replace(";", "\n"))
    for text in (sources or {}).values():
        if isinstance(text, str):
            mods += modules_in_source(text)
    mods += list(extra_modules)
    return for_modules(mods, skip=_cuda_libs.image_packages(image) if image else ())


def local_modules(modules: Iterable[str]) -> List[str]:
    """Of `modules`, the top-level ones that are your own code: imported here
    from a file, and neither the standard library nor a package the job can
    install from PyPI (one installed from a local folder counts as your own).
    A job cannot import them, so cloudpickle ships them by value."""
    stdlib = _stdlib()
    index = _module_index()
    out: List[str] = []
    for name in modules:
        top = name.split(".")[0]
        if top in out or top in stdlib or top in ("__main__", "pogoro"):
            continue
        mod = sys.modules.get(top)
        path = getattr(mod, "__file__", None)
        if not path:
            continue
        if top in index:
            if not all(_local_install_named(d) for d in index[top]):
                continue
        elif "site-packages" in path or "dist-packages" in path:
            continue
        out.append(top)
    return out


def _local_install_named(dist_name: str) -> bool:
    try:
        return bool(_local_install(metadata.distribution(dist_name)))
    except metadata.PackageNotFoundError:
        return False


# -- package files ----------------------------------------------------------------

def from_file(path: str, *, extras: Iterable[str] = ()) -> List[str]:
    """The packages a requirements file (`requirements*.txt`), `pyproject.toml`
    (`[project] dependencies`), `pylock.toml` or `uv.lock` lists, with
    environment markers applied for a Linux job on this Python version. Lines
    that are installer options (`-e`, `--index-url`, ...) and direct URLs are
    left out with a warning: the job installs from PyPI.

    From a `uv.lock`, the project's dependencies (and its optional
    dependencies named in `extras`), each pinned to the locked version;
    dependency groups such as `dev` are not included."""
    base = os.path.basename(path)
    if base == "uv.lock":
        return _uv_lock(_toml(path), path, extras)
    if base.endswith(".txt"):
        return _requirements(path, set())
    data = _toml(path)
    if base == "pyproject.toml":
        deps = (data.get("project") or {}).get("dependencies") or []
        return _keep([str(d) for d in deps], path)
    if base.startswith("pylock"):
        out = []
        for pkg in data.get("packages") or []:
            name, version = pkg.get("name"), pkg.get("version")
            if not name:
                continue
            marker = pkg.get("marker")
            if marker and not _marker_true(str(marker)):
                continue
            if not version or pkg.get("directory") or pkg.get("vcs") or pkg.get("archive"):
                warnings.warn(f"pogoro: {path}: leaving out {name} (not from a package index)", stacklevel=2)
                continue
            out.append(f"{name}=={version}")
        return out
    raise ValueError(f"packages={path!r}: expected requirements*.txt, pyproject.toml, pylock.toml or uv.lock")


def _uv_lock(data: Mapping[str, Any], path: str, extras: Iterable[str]) -> List[str]:
    """Walk a uv.lock from the project's own package(s) along each dependency
    whose marker holds in the job, and pin every package reached that comes
    from a package index."""
    packages = [p for p in data.get("package") or [] if isinstance(p, dict) and p.get("name")]
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for pkg in packages:
        by_name.setdefault(_norm(str(pkg["name"])), []).append(pkg)

    def own(pkg: Mapping[str, Any]) -> bool:
        source = pkg.get("source") or {}
        return source.get("editable") == "." or source.get("virtual") == "."

    roots = [p for p in packages if own(p)]
    if not roots:  # a workspace whose root is not a package: all its members
        members = {_norm(str(m)) for m in (data.get("manifest") or {}).get("members") or []}
        roots = [p for p in packages if _norm(str(p["name"])) in members]
    if not roots:
        raise ValueError(f"{path}: no project package found in the lock file")

    def target(edge: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        found = by_name.get(_norm(str(edge.get("name", ""))), [])
        if "version" in edge:
            found = [p for p in found if p.get("version") == edge["version"]]
        if "source" in edge:
            found = [p for p in found if p.get("source") == edge["source"]]
        return found[0] if found else None

    pins: Dict[str, str] = {}
    left_out: Set[str] = set()
    seen: Set[Tuple[str, str, str]] = set()
    todo: List[Tuple[Dict[str, Any], str]] = []
    for root in roots:
        todo.append((root, ""))
        todo += [(root, e) for e in extras]
    while todo:
        pkg, extra = todo.pop()
        key = (_norm(str(pkg["name"])), str(pkg.get("version", "")), extra)
        if key in seen:
            continue
        seen.add(key)
        if not extra and pkg not in roots:
            name, source = str(pkg["name"]), pkg.get("source") or {}
            if "registry" in source and pkg.get("version"):
                pins.setdefault(key[0], f"{name}=={pkg['version']}")
            elif key[0] not in left_out:
                left_out.add(key[0])
                warnings.warn(f"pogoro: {path}: leaving out {name} (not from a package index); "
                              "publish it or list what the job needs in packages=", stacklevel=3)
        edges = (pkg.get("optional-dependencies") or {}).get(extra, []) if extra else pkg.get("dependencies")
        for edge in edges or []:
            marker = edge.get("marker")
            if marker and not _marker_true(str(marker)):
                continue
            dep = target(edge)
            if dep is None:
                continue
            todo.append((dep, ""))
            todo += [(dep, str(e)) for e in edge.get("extra") or []]
    return [pins[k] for k in sorted(pins)]


def _toml(path: str) -> Dict[str, Any]:
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        try:
            import tomli as tomllib
        except ImportError:
            raise ValueError(f"reading {os.path.basename(path)} needs Python 3.11 or the tomli package "
                             "(pip install tomli)") from None
    with open(path, "rb") as f:
        result: Dict[str, Any] = tomllib.load(f)
    return result


def _requirements(path: str, seen: Set[str]) -> List[str]:
    real = os.path.realpath(path)
    if real in seen:
        return []
    seen.add(real)
    with open(path, encoding="utf-8") as f:
        text = f.read().replace("\\\n", " ")
    out: List[str] = []
    for raw in text.split("\n"):
        line = re.split(r"(^|\s)#", raw, maxsplit=1)[0].strip()
        if not line:
            continue
        m = re.match(r"^(-r|--requirement)[\s=]+(\S+)$", line)
        if m:
            out += _requirements(os.path.join(os.path.dirname(path), m.group(2)), seen)
            continue
        line = re.split(r"\s--hash[=\s]", line, maxsplit=1)[0].strip()
        out += _keep([line], path)
    return out


def _keep(lines: Sequence[str], path: str) -> List[str]:
    """Requirement lines as single install entries, markers applied."""
    out = []
    for line in lines:
        req, _, marker = line.partition(";")
        req = req.strip()
        if marker.strip() and not _marker_true(marker):
            continue
        if req.startswith("-") or "://" in req or " @ " in req or req.startswith((".", "/")):
            warnings.warn(f"pogoro: {path}: leaving out {req!r} (the job installs packages from PyPI)",
                          stacklevel=3)
            continue
        out.append(re.sub(r"\s+", "", req))
    return out


# -- environment markers (PEP 508), for a Linux job on this Python version -------

_MARKER_TOKEN = re.compile(r"""\s*(?:(?P<str>'[^']*'|"[^"]*")|(?P<op>===|==|!=|<=|>=|~=|<|>|\(|\)|not\s+in\b|in\b|and\b|or\b)|(?P<name>[A-Za-z_][A-Za-z0-9_.]*))""")


def _marker_env() -> Dict[str, str]:
    v = sys.version_info
    return {"os_name": "posix", "sys_platform": "linux", "platform_system": "Linux",
            "platform_machine": "x86_64", "platform_release": "", "platform_version": "",
            "python_version": f"{v.major}.{v.minor}", "python_full_version": f"{v.major}.{v.minor}.{v.micro}",
            "implementation_name": "cpython", "platform_python_implementation": "CPython",
            "implementation_version": f"{v.major}.{v.minor}.{v.micro}", "extra": ""}


def _marker_true(marker: str) -> bool:
    """Whether a marker holds in the job. A marker this cannot read counts as true."""
    tokens: _Tokens = []
    pos = 0
    marker = marker.strip()
    while pos < len(marker):
        m = _MARKER_TOKEN.match(marker, pos)
        if not m or m.end() == pos:
            return True
        kind = m.lastgroup or ""
        tokens.append((kind, m.group(kind)))
        pos = m.end()
        while pos < len(marker) and marker[pos].isspace():
            pos += 1
    env = _marker_env()
    try:
        value, rest = _or(tokens, env)
    except (IndexError, KeyError, ValueError):
        return True
    return value if not rest else True


_Tokens = List[Tuple[str, str]]


def _or(t: _Tokens, env: Dict[str, str]) -> Tuple[bool, _Tokens]:
    left, t = _and(t, env)
    while t and t[0] == ("op", "or"):
        right, t = _and(t[1:], env)
        left = left or right
    return left, t


def _and(t: _Tokens, env: Dict[str, str]) -> Tuple[bool, _Tokens]:
    left, t = _atom(t, env)
    while t and t[0] == ("op", "and"):
        right, t = _atom(t[1:], env)
        left = left and right
    return left, t


def _atom(t: _Tokens, env: Dict[str, str]) -> Tuple[bool, _Tokens]:
    if t[0] == ("op", "("):
        value, t = _or(t[1:], env)
        if not t or t[0] != ("op", ")"):
            raise ValueError("unbalanced")
        return value, t[1:]
    a, op, b = t[0], t[1], t[2]
    if op[0] != "op":
        raise ValueError("no operator")
    return _compare(_value(a, env), " ".join(op[1].split()), _value(b, env)), t[3:]


def _value(tok: Tuple[str, str], env: Dict[str, str]) -> str:
    kind, text = tok
    if kind == "str":
        return str(text[1:-1])
    if kind == "name":
        return env[text]
    raise ValueError("not a value")


def _version(s: str) -> Optional[Tuple[int, ...]]:
    if not re.fullmatch(r"\d+(\.\d+)*", s):
        return None
    return tuple(int(x) for x in s.split("."))


def _compare(a: str, op: str, b: str) -> bool:
    if op == "in":
        return a in b
    if op == "not in":
        return a not in b
    if op in ("==", "!=") and b.endswith(".*"):  # python_full_version == '3.10.*'
        have, prefix = _version(a), _version(b[:-2])
        if have is not None and prefix is not None:
            match = (have + (0,) * len(prefix))[:len(prefix)] == prefix
            return match if op == "==" else not match
    va, vb = _version(a), _version(b)
    if va is None or vb is None:
        if op in ("==", "==="):
            return a == b
        if op == "!=":
            return a != b
        raise ValueError(f"cannot compare {a!r} {op} {b!r}")
    if op == "~=":
        prefix = vb[:-1]
        return _cmp(va, vb) >= 0 and va[:len(prefix)] == prefix
    c = _cmp(va, vb)
    return {"==": c == 0, "===": c == 0, "!=": c != 0, "<": c < 0, "<=": c <= 0, ">": c > 0, ">=": c >= 0}[op]


def _cmp(a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    n = max(len(a), len(b))
    a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return (a > b) - (a < b)


def resolve(packages: Any, *, command: Any = "", sources: Optional[Mapping[str, str]] = None,
            image: Optional[str] = None, extra_modules: Iterable[str] = ()) -> Optional[List[str]]:
    """`packages=` as a list: "auto" finds them in the code, a file name reads
    the file, anything else is kept as given."""
    if not isinstance(packages, str):
        return None if packages is None else list(packages)
    if packages == AUTO:
        return for_code(command, sources, image=image, extra_modules=extra_modules)
    if is_file_spec(packages) or os.path.isfile(packages):
        return from_file(packages)
    raise ValueError(f"packages={packages!r}: pass a list of packages, \"auto\", or a requirements, "
                     "pyproject.toml, pylock.toml or uv.lock file")
