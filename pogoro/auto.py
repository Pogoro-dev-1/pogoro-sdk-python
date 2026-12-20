"""Auto job size: pick the runtime, CPUs, memory and (for CUDA code) a GPU class
from the job itself.

    r = pogoro.invoke("python train.py", resources="auto")

The rules are the same in every Pogoro SDK and in the desktop app; the cases in
tests/shared/auto_cases.json (the same cases every Pogoro SDK and the
coordinator run) pin them. Auto only fills what you
left unset: a runtime, image, gpu, job_class, cpu or ram_mb you pass is kept.

Before anything is submitted, the pick and its estimated price (from the public
GET /v1/job-size) go to `on_estimate`, which prints them to stderr by default
and can return False to submit nothing.
"""

from __future__ import annotations

import posixpath
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from . import cuda_libs as _cuda_libs

__all__ = ["AutoPlan", "Estimate", "infer", "estimate", "describe_reason", "describe_problem"]

RUNTIME_PYTHON = "python"
RUNTIME_DATASCIENCE = "datascience"
RUNTIME_NODE = "node"
RUNTIME_PYTORCH = "pytorch"
RUNTIME_CUDA = "cuda"

REASON_GPU = "gpu"
REASON_TORCH = "torch"
REASON_DATA_SCIENCE = "data_science"
REASON_ML = "ml"
REASON_PARALLEL = "parallel"
REASON_DATA = "data"
REASON_CPU_CAPPED = "cpu_capped"
REASON_RAM_CAPPED = "ram_capped"
REASON_CUDA_FALLBACK = "cuda_fallback"
PROBLEM_GPU_NEEDS_NETWORK = "gpu_needs_network"
PROBLEM_GPU_UNPRICED = "gpu_unpriced"
PROBLEM_DATA_TOO_BIG = "data_exceeds_max_ram"

_BASE = (1, 2048)
_DS = (2, 4096)
_ML = (4, 8192)
_PARALLEL = (4, 4096)
_DATA_HEADROOM_MB = 1024
_DEFAULT_STEP_MB = 64
_MIB = 1 << 20

_TORCH = {"torch", "torchvision", "torchaudio"}
_ML_MODS = {"tensorflow", "jax", "jaxlib", "keras", "transformers"}
_DS_MODS = {"numpy", "pandas", "scipy", "sklearn", "matplotlib", "polars", "seaborn", "statsmodels", "pyarrow"}
_PARALLEL_MODS = {"multiprocessing", "joblib", "concurrent", "ray", "dask"}
_GPU_MODS = {"cupy", "pycuda"}
_PYTHON_TOOLS = {"pip", "pip3", "pytest", "jupyter", "uv", "poetry"}
_NODE_TOOLS = {"node", "nodejs", "npm", "npx", "yarn", "pnpm"}
_PYTHON_FILES = {"requirements.txt", "pyproject.toml", "setup.py", "pipfile"}
_CUDA_MARKERS = (".cuda(", "torch.cuda", "'cuda", '"cuda', "nvidia-smi")
_PARALLEL_MARKERS = ("n_jobs=-1", "worker_threads", "nproc", "xargs -p", "make -j")
_DS_INSTALL = {"sklearn": "scikit-learn"}
_WORD_SEPS = set(" \t\n\r;&|()<>'\"`")


@dataclass(frozen=True)
class Estimate:
    """An Auto pick's price, in micros of `currency` (1,000,000 = $1)."""
    tick_micros: int
    hourly_micros: int
    max_micros: int
    timeout_s: int
    tick_seconds: int
    currency: str = "USD"

    @property
    def max_usd(self) -> float:
        return self.max_micros / 1_000_000


@dataclass
class AutoPlan:
    """What Auto picked. `job_class` is a GPU class (cpu and ram_mb are then 0).
    `reasons` and `problems` are stable codes; `describe()` puts them in words."""
    runtime: str
    job_class: str = ""
    cpu: int = 0
    ram_mb: int = 0
    reasons: List[str] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)
    install: List[str] = field(default_factory=list)
    estimate: Optional[Estimate] = None
    # What the job is actually submitted with, once explicit settings are applied.
    submit: Dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        from .models import format_usd
        if self.job_class:
            size = f"GPU class {self.job_class}"
        else:
            size = f"{self.cpu} CPU{'s' if self.cpu != 1 else ''}, {_gib(self.ram_mb)} memory"
        where = self.submit.get("image") or self.submit.get("runtime") or self.runtime
        line = f"pogoro auto: {size}, {where}"
        if self.estimate is None:
            line += "; the coordinator publishes no price for this class, so none can be shown"
        else:
            e = self.estimate
            line += (f"; about {format_usd(e.hourly_micros)}/hour, up to {format_usd(e.max_micros)} "
                     f"if it runs the full {_duration(e.timeout_s)}")
        words = [describe_reason(r) for r in self.reasons] + [describe_problem(p) for p in self.problems]
        return line + "".join("\n  " + w for w in words if w)


def _gib(mb: int) -> str:
    return f"{mb // 1024} GiB" if mb % 1024 == 0 else f"{mb / 1024:.2f} GiB"


def _duration(s: int) -> str:
    if s % 3600 == 0:
        return f"{s // 3600} hour{'s' if s != 3600 else ''}"
    if s % 60 == 0:
        return f"{s // 60} minutes"
    return f"{s} seconds"


def describe_reason(code: str) -> str:
    return {
        REASON_GPU: "the code uses CUDA, so a GPU class (GPU jobs have no network and need a verified account)",
        REASON_TORCH: "uses PyTorch, so the pytorch runtime",
        REASON_DATA_SCIENCE: "uses NumPy, pandas or similar: 2 CPUs, 4 GiB",
        REASON_ML: "runs a model on the CPU: 4 CPUs, 8 GiB",
        REASON_PARALLEL: "runs work in parallel: at least 4 CPUs",
        REASON_DATA: "memory raised to hold the input data twice, plus 1 GiB",
        REASON_CPU_CAPPED: "CPUs capped at the coordinator's limit",
        REASON_RAM_CAPPED: "memory capped at the coordinator's limit",
        REASON_CUDA_FALLBACK: "the code uses CUDA but no GPU fits, so it runs on CPUs through the CUDA fallback",
    }.get(code, code)


def describe_problem(code: str) -> str:
    return {
        PROBLEM_GPU_NEEDS_NETWORK: "the code uses CUDA, but the job installs packages and GPU jobs have no network; "
                                   "kept on CPUs (use an image with the packages, and gpu=True)",
        PROBLEM_GPU_UNPRICED: "the code uses CUDA, but the coordinator publishes no GPU price; kept on CPUs "
                              "(pass gpu=True to ask for one anyway)",
        PROBLEM_DATA_TOO_BIG: "the input data needs more memory than the largest size; picked the largest",
    }.get(code, code)


# -- rules -------------------------------------------------------------------

def infer(command: str, *, files: Sequence[Mapping[str, Any]] = (), texts: Optional[Mapping[str, str]] = None,
          packages: Sequence[str] = (), installs: bool = False, data_bytes: int = 0,
          default_runtime: str = "python", bounds: Optional[Mapping[str, Any]] = None,
          gpu_classes: Sequence[Mapping[str, Any]] = ()) -> AutoPlan:
    """The pure rule set. `files` are {"path", "size"}; `texts` maps a path to its
    source; `bounds` and `gpu_classes` are GET /v1/job-size fields."""
    b = dict(bounds or {})
    cmd = command.lower()
    text_items = sorted((texts or {}).items())
    lang = _language(cmd, files, text_items)
    mods = _modules(cmd, text_items, packages)
    scan = cmd + "".join("\n" + t.lower() for _, t in text_items)

    torch, ml, ds = bool(mods & _TORCH), bool(mods & _ML_MODS), bool(mods & _DS_MODS)
    parallel = bool(mods & _PARALLEL_MODS) or any(m in scan for m in _PARALLEL_MARKERS)
    cuda = bool(mods & _GPU_MODS) or any(m in scan for m in _CUDA_MARKERS)
    for p in packages:
        lp = p.lower()
        if _pkg_name(lp).startswith("cupy") or "[cuda" in lp:
            cuda = True
    if not cuda:
        # A library that only runs with CUDA (cuda_libs.json): its import,
        # package, file (*.cu, TensorRT engines), command or call.
        named: Dict[str, Optional[str]] = dict(texts or {})
        for f in files:
            named.setdefault(str(f.get("path", "")), None)
        cuda = any(lib.cuda for lib in _cuda_libs.detect(command, named, list(packages)))
    installs = installs or len(packages) > 0

    plan = AutoPlan(runtime="")
    if cuda:
        if installs:
            plan.problems.append(PROBLEM_GPU_NEEDS_NETWORK)
        elif not gpu_classes:
            plan.problems.append(PROBLEM_GPU_UNPRICED)
        else:
            plan.job_class = _pick_gpu(gpu_classes)
            plan.runtime = RUNTIME_PYTORCH if (lang == RUNTIME_PYTHON or torch) else RUNTIME_CUDA
            plan.reasons.append(REASON_GPU)
            if torch:
                plan.reasons.append(REASON_TORCH)
            return plan

    if torch:
        plan.runtime = RUNTIME_PYTORCH
        plan.reasons.append(REASON_TORCH)
    elif lang == RUNTIME_PYTHON and ds and not installs:
        plan.runtime = RUNTIME_DATASCIENCE
    elif lang in (RUNTIME_PYTHON, RUNTIME_NODE):
        plan.runtime = lang
    else:
        plan.runtime = default_runtime or RUNTIME_PYTHON
    if ds:
        plan.install = [_DS_INSTALL.get(m, m) for m in sorted(mods) if m in _DS_MODS]

    cpu, ram = _BASE
    if ds:
        cpu, ram = _DS
        plan.reasons.append(REASON_DATA_SCIENCE)
    if torch or ml:
        cpu, ram = _ML
        plan.reasons.append(REASON_ML)
    if parallel:
        cpu, ram = max(cpu, _PARALLEL[0]), max(ram, _PARALLEL[1])
        plan.reasons.append(REASON_PARALLEL)
    data = max(int(data_bytes), 0) + sum(max(int(f.get("size", 0)), 0) for f in files)
    data_need = 0
    if data > 0:
        data_need = _DATA_HEADROOM_MB + (2 * data + _MIB - 1) // _MIB
        if data_need > ram:
            ram = data_need
            plan.reasons.append(REASON_DATA)

    step = int(b.get("ram_step_mb") or 0) or _DEFAULT_STEP_MB
    max_cpu, min_ram, max_ram = int(b.get("max_cpu") or 0), int(b.get("min_ram_mb") or 0), int(b.get("max_ram_mb") or 0)
    if max_cpu > 0 and cpu > max_cpu:
        cpu = max_cpu
        plan.reasons.append(REASON_CPU_CAPPED)
    ram = _round_up(ram, step)
    if min_ram > 0 and ram < min_ram:
        ram = _round_up(min_ram, step)
    if max_ram > 0 and ram > max_ram:
        ram = max_ram // step * step
        plan.reasons.append(REASON_RAM_CAPPED)
        if data_need > max_ram:
            plan.problems.append(PROBLEM_DATA_TOO_BIG)
    plan.cpu, plan.ram_mb = cpu, ram
    return plan


def _pick_gpu(classes: Sequence[Mapping[str, Any]]) -> str:
    names = [str(c["name"]) for c in classes]
    if "gpu.s" in names:
        return "gpu.s"
    best = min(classes, key=lambda c: (int(c.get("price_per_tick_micros", 0)), str(c["name"])))
    return str(best["name"])


def _round_up(v: int, step: int) -> int:
    return (v + step - 1) // step * step


def _words(cmd: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    for ch in cmd:
        if ch in _WORD_SEPS:
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def _is_python(w: str) -> bool:
    return w.startswith("python") and all(c in "0123456789." for c in w[len("python"):])


def _language(cmd: str, files: Sequence[Mapping[str, Any]], texts: List[Tuple[str, str]]) -> str:
    for w in _words(cmd):
        base = w[w.rfind("/") + 1:]
        if _is_python(base) or base in _PYTHON_TOOLS or base.endswith(".py"):
            return RUNTIME_PYTHON
        if base in _NODE_TOOLS or base.endswith((".js", ".mjs", ".cjs")):
            return RUNTIME_NODE
    node = False
    for p in [str(f.get("path", "")) for f in files] + [p for p, _ in texts]:
        base = posixpath.basename(p).lower()
        if base.endswith(".py") or base in _PYTHON_FILES:
            return RUNTIME_PYTHON
        if base == "package.json" or base.endswith((".js", ".mjs", ".cjs", ".ts")):
            node = True
    return RUNTIME_NODE if node else ""


def _modules(cmd: str, texts: List[Tuple[str, str]], packages: Sequence[str]) -> Set[str]:
    out: Set[str] = set()
    _scan_imports(cmd.replace("'", "\n").replace('"', "\n"), out)
    for path, text in texts:
        lower = path.lower()
        if lower.endswith(".py"):
            _scan_imports(text.lower(), out)
        elif posixpath.basename(lower) == "requirements.txt":
            for line in text.lower().split("\n"):
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("-"):
                    continue
                _add_package(line, out)
    for p in packages:
        _add_package(p.lower(), out)
    return out


def _scan_imports(text: str, out: Set[str]) -> None:
    for stmt in text.replace(";", "\n").split("\n"):
        stmt = stmt.strip(" \t\r\n\v\f")
        if stmt.startswith("import "):
            for part in stmt[len("import "):].split(","):
                name = _top_module(part)
                if name:
                    out.add(name)
        elif stmt.startswith("from "):
            name = _top_module(stmt[len("from "):])
            if name:
                out.add(name)


def _top_module(s: str) -> str:
    s = s.strip(" \t\r\n\v\f")
    for i, ch in enumerate(s):
        if ch in " .\t":
            s = s[:i]
            break
    if not s or not _is_ident(s):
        return ""
    return s


def _is_ident(s: str) -> bool:
    for i, ch in enumerate(s):
        if ch == "_" or "a" <= ch <= "z" or (i > 0 and "0" <= ch <= "9"):
            continue
        return False
    return True


def _add_package(spec: str, out: Set[str]) -> None:
    name = _pkg_name(spec)
    if not name:
        return
    out.add(name)
    if name == "scikit-learn":
        out.add("sklearn")


def _pkg_name(spec: str) -> str:
    for i, ch in enumerate(spec):
        if ch in "<>=!~[; @":
            spec = spec[:i]
            break
    return spec.strip(" \t\r\n\v\f").replace("_", "-")


# -- price ---------------------------------------------------------------------

def estimate(info: Mapping[str, Any], *, cpu: int = 0, ram_mb: int = 0, job_class: str = "",
             timeout_s: int = 3600) -> Optional[Estimate]:
    """The price of a size or GPU class over `timeout_s`, with the coordinator's
    published rates and its rounding (ceil per tick, billed in whole ticks).
    None when the class has no published price."""
    tick_s = int(info.get("tick_seconds") or 30)
    if job_class:
        prices = {str(c["name"]): int(c["price_per_tick_micros"]) for c in info.get("gpu_classes") or []}
        if job_class not in prices:
            return None
        tick = prices[job_class]
    else:
        if cpu <= 0 or ram_mb <= 0:
            return None
        num = (cpu * int(info["cpu_price_per_hour_micros"]) * 1024 + ram_mb * int(info["ram_price_per_gb_hour_micros"])) * tick_s
        tick = -(-num // (1024 * 3600))
    ticks = -(-int(timeout_s) // tick_s) if timeout_s > 0 else 0
    return Estimate(tick_micros=tick, hourly_micros=tick * 3600 // tick_s, max_micros=tick * ticks,
                    timeout_s=int(timeout_s), tick_seconds=tick_s, currency=str(info.get("currency") or "USD"))


def print_estimate(plan: AutoPlan) -> bool:
    """The default `on_estimate`: print the pick and its price to stderr, then go on."""
    print(plan.describe(), file=sys.stderr)
    return True


EstimateHook = Callable[[AutoPlan], Any]
