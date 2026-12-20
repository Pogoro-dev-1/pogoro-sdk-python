"""CUDA fallback: run PyTorch code written for NVIDIA GPUs where there is none.

    import pogoro.accel
    pogoro.accel.enable()      # before or after `import torch`

    model = Net().cuda()       # lands on the CPU (or Apple's GPU) instead
    x = torch.randn(8, 3, device="cuda")
    with torch.autocast("cuda"):
        y = model(x)

After `enable()`, code that asks for CUDA runs on the best device this machine
has: a real CUDA GPU when there is one (nothing is changed then), else Apple's
GPU (MPS), else an Intel GPU (XPU), else the CPU. It needs no change to your
code and works on a laptop as well as in a Pogoro job, so the same script runs
on a GPU host, a CPU-only host and your Mac.

What it does:

* Moves CUDA tensors and modules to that device: `.cuda()`, `.to("cuda")`,
  `device="cuda"` on tensor factories, `torch.load` of a GPU checkpoint.
* Answers the `torch.cuda` questions programs ask before they start
  (`is_available`, `device_count`, `get_device_name`, memory, streams,
  events, seeds), so a program that refuses to run without a GPU runs. Pass
  `emulate=False` to keep `torch.cuda.is_available()` False instead.
* Maps mixed precision to what the device does fast: CUDA float16 autocast
  becomes bfloat16 on CPUs that have bfloat16 instructions (AMX or
  AVX512-BF16), float16 on MPS, and full precision elsewhere. Loss scaling
  is turned off where it is not needed.
* Sets the math libraries' thread count to the CPUs the process may use
  (container CPU quota included), so a job does not oversubscribe its host.

Other CUDA libraries get a CPU stand-in when they are imported (nothing
loads unless the program imports it), and only when there is no CUDA GPU:

* CuPy: NumPy and SciPy behind CuPy's names (`cupy.asnumpy`, `.get()`,
  `get_array_module`, `cupyx.scipy`, `cupy.cuda` devices, streams and memory
  pools). Its custom kernels (`RawKernel`, `ElementwiseKernel`, ...) need a GPU.
* Numba CUDA kernels run in Numba's own CUDA simulator; Triton kernels in
  Triton's interpreter.
* ONNX Runtime sessions drop the CUDA and TensorRT providers and run on the
  CPU provider.
* NVIDIA DALI pipelines run their CPU operators, and the GPU video reader is
  replaced by a CPU reader (PyAV or OpenCV) with the same outputs.
* xFormers `memory_efficient_attention` and FlashAttention `flash_attn_func`
  run as PyTorch's `scaled_dot_product_attention`.
* TensorFlow and JAX are told there is no GPU, so they run on the CPU.
* Faiss GPU indexes become CPU indexes; NVML (`pynvml`) and, in a job,
  `nvidia-smi` describe the emulated device.

Code that needs a real GPU (PyCUDA, TensorRT, custom CUDA kernels, vLLM and
the like) fails with its usual error. CPUs are slower than a GPU: a CPU runs
a convolutional model roughly 5 to 50 times slower, so it fits inference,
small training runs and testing; split long work across jobs
(`Client.run_many`).

This module uses only the standard library and imports no other Pogoro module:
the SDKs copy it into a job as `sitecustomize.py`, where Python loads it at
start, when a job is submitted with `emulate_gpu=True` or, with `gpu_enabled=True`,
falls back to CPUs.
Settings come from the environment there: PGR_ACCEL (auto, cpu, mps, off),
PGR_ACCEL_EMULATE (1 or 0), PGR_ACCEL_PRECISION (auto, bf16, fp32) and
PGR_ACCEL_THREADS.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import math
import os
import sys
import time
import types

SHIM_VERSION = 2

__all__ = ["enable", "disable", "status", "device", "cpu_count", "bf16_supported", "optimize_for_inference",
           "SHIM_VERSION"]

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS")
# Modules patched right after they are imported, and the patch for each.
_HOOKED = {"torch": "_patch_torch", "numba": "_patch_numba", "onnxruntime": "_patch_onnxruntime",
           "nvidia.dali": "_patch_dali", "xformers.ops": "_patch_xformers", "xformers.ops.fmha": "_patch_xformers",
           "faiss": "_patch_faiss", "pynvml": "_patch_nvml"}
# Packages replaced by a stand-in module when there is no CUDA GPU: always, or
# only when the real one is not installed.
_STANDIN_ALWAYS = ("cupy", "cupyx", "flash_attn")
_STANDIN_IF_MISSING = ("xformers",)

_MISSING = object()

_state = {"enabled": False, "mode": "off", "device": "", "emulate": True, "precision": "auto", "threads": 0,
          "patched_torch": False, "finder": None, "saved": [], "note": "", "gpu": False, "patched": set(),
          "standins": [], "env": []}


# -- the machine ---------------------------------------------------------------

def cpu_count() -> int:
    """The CPUs this process may use: the smallest of the CPU affinity, the
    container's CPU quota (cgroup v2 or v1) and os.cpu_count(), at least 1."""
    counts = []
    try:
        counts.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    quota = _cgroup_quota()
    if quota:
        counts.append(quota)
    counts.append(os.cpu_count() or 1)
    return max(1, min(counts))


def _cgroup_quota() -> int:
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            q, p = f.read().split()[:2]
        if q != "max" and int(p) > 0:
            return max(1, math.ceil(int(q) / int(p)))
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            q = int(f.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            p = int(f.read())
        if q > 0 and p > 0:
            return max(1, math.ceil(q / p))
    except (OSError, ValueError):
        pass
    return 0


def bf16_supported() -> bool:
    """True when this CPU has bfloat16 matrix instructions (Intel AMX or
    AVX512-BF16), where bfloat16 autocast is faster than full precision."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    return bool(flags & {"amx_bf16", "avx512_bf16"})
    except OSError:
        pass
    return False


def _mem_info():
    """(available, total) memory in bytes, best effort."""
    try:
        vals = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                vals[k] = int(v.split()[0]) * 1024
        return vals.get("MemAvailable", vals.get("MemFree", 0)), vals.get("MemTotal", 0)
    except (OSError, ValueError):
        pass
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return total // 2, total
    except (ValueError, OSError, AttributeError):
        return 0, 0


# -- public --------------------------------------------------------------------

def enable(device: str | None = None, *, emulate: bool | None = None, precision: str | None = None,
           threads: int | None = None) -> str:
    """Turn the fallback on and return the mode ("auto", "cpu" or "mps").

    `device`: "auto" (default) picks a real CUDA GPU, else MPS, else XPU, else
    the CPU; "cpu" or "mps" forces one even when CUDA is present. `emulate`
    (default True) makes `torch.cuda` report one device. `precision`: "auto"
    (default), "bf16" or "fp32" for what CUDA autocast becomes. `threads`
    (default: `cpu_count()`) sets the math libraries' threads; 0 leaves them.
    Safe to call more than once; the first call's settings stay."""
    if _state["enabled"]:
        return _state["mode"]
    env = os.environ
    mode = (device or env.get("PGR_ACCEL") or "auto").strip().lower()
    if mode in ("off", "0", "none", "gpu", "cuda"):
        _state["mode"] = "off"
        return "off"
    if mode not in ("auto", "cpu", "mps"):
        raise ValueError(f"device must be auto, cpu or mps (got {mode!r})")
    if emulate is None:
        emulate = (env.get("PGR_ACCEL_EMULATE") or "1").strip() not in ("0", "false", "no")
    precision = (precision or env.get("PGR_ACCEL_PRECISION") or "auto").strip().lower()
    if precision not in ("auto", "bf16", "fp32"):
        raise ValueError(f"precision must be auto, bf16 or fp32 (got {precision!r})")
    if threads is None:
        raw = (env.get("PGR_ACCEL_THREADS") or "").strip()
        threads = int(raw) if raw.isdigit() else cpu_count()
    _state.update(enabled=True, mode=mode, emulate=bool(emulate), precision=precision, threads=int(threads))
    _state["gpu"] = _gpu_present()
    if threads > 0:
        for name in _THREAD_VARS:
            env.setdefault(name, str(threads))
    if not _state["gpu"]:
        _no_gpu_env()
    for name in _HOOKED:
        if name in sys.modules:
            _after_import(name, sys.modules[name])
    if _state["finder"] is None:
        _state["finder"] = _Finder()
        sys.meta_path.insert(0, _state["finder"])
    return mode


def disable() -> None:
    """Undo `enable()`: restore every patched attribute and environment
    variable, forget the stand-in modules and remove the import hook."""
    finder = _state["finder"]
    if finder is not None and finder in sys.meta_path:
        sys.meta_path.remove(finder)
    for obj, name, old in reversed(_state["saved"]):
        if old is _MISSING:
            delattr(obj, name)
        else:
            setattr(obj, name, old)
    for name, old in reversed(_state["env"]):
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old
    for name in _state["standins"]:
        sys.modules.pop(name, None)
    _state.update(enabled=False, mode="off", device="", finder=None, saved=[], patched_torch=False, note="",
                  gpu=False, patched=set(), standins=[], env=[])


def status() -> dict:
    """What the fallback did: mode, device, emulate, precision, threads, note,
    and `standins`: the stand-in modules loaded so far."""
    out = {k: _state[k] for k in ("enabled", "mode", "device", "emulate", "precision", "threads", "note")}
    out["standins"] = sorted({n.split(".")[0] for n in _state["standins"]})
    return out


def device() -> str:
    """The device CUDA work runs on: "cuda", "mps", "xpu" or "cpu" ("" before torch loads)."""
    return _state["device"]


def optimize_for_inference(model):
    """Ready a model for fast CPU or MPS inference: eval mode, no gradients, and
    channels-last memory for convolutional models (faster with oneDNN). Returns
    the model; use it under `torch.inference_mode()`."""
    import torch
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if any(isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d)) for m in model.modules()):
        try:
            model = model.to(memory_format=torch.channels_last)
        except (RuntimeError, TypeError):
            pass
    return model


# -- import hook ---------------------------------------------------------------

def _gpu_present() -> bool:
    """Whether this machine has an NVIDIA GPU the CUDA libraries can use. Only
    "auto" looks; "cpu" and "mps" mean no."""
    if _state["mode"] != "auto":
        return False
    if any(os.path.exists(p) for p in ("/dev/nvidiactl", "/dev/nvidia0")):
        return True
    if os.path.exists("/dev/dxg"):  # WSL and Hyper-V guests: a GPU only with NVIDIA's driver library
        dirs = ["/usr/lib/wsl/lib"] + (os.environ.get("LD_LIBRARY_PATH") or "").split(":")
        return any(d and os.path.exists(os.path.join(d, "libcuda.so.1")) for d in dirs)
    return False


def _setenv(name, value):
    _state["env"].append((name, os.environ.get(name)))
    os.environ[name] = value


def _no_gpu_env():
    """Settings read when a library loads: Numba's CUDA simulator, Triton's
    interpreter, and no GPU for TensorFlow and JAX."""
    env = os.environ
    for name, value in (("NUMBA_ENABLE_CUDASIM", "1"), ("TRITON_INTERPRET", "1"), ("CUDA_VISIBLE_DEVICES", "-1")):
        if name not in env:
            _setenv(name, value)
    platforms = [p.strip().lower() for p in (env.get("JAX_PLATFORMS") or "").split(",") if p.strip()]
    if sys.platform.startswith("linux") and not [p for p in platforms if p not in ("cuda", "gpu", "rocm")]:
        _setenv("JAX_PLATFORMS", "cpu")


def _standin_root(name):
    root = name.split(".")[0]
    if root in _STANDIN_ALWAYS:
        return root
    if root in _STANDIN_IF_MISSING:
        if root in _state["standins"]:
            return root
        if name == root and root not in sys.modules and importlib.machinery.PathFinder.find_spec(root) is None:
            return root
    return None


class _Finder(importlib.abc.MetaPathFinder):
    """Patches a library right after it is imported, or gives a stand-in in its
    place, so a job that never imports it pays nothing."""

    def find_spec(self, name, path=None, target=None):
        if not _state["gpu"] and _standin_root(name) and _standin_module(name, probe=True):
            return importlib.machinery.ModuleSpec(name, _StandinLoader(), is_package=True)
        if name not in _HOOKED:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        if loader is None or not hasattr(loader, "exec_module"):
            return spec
        spec.loader = _Loader(loader, name)
        return spec


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, name):
        self._inner, self._name = inner, name

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        _after_import(self._name, module)

    def __getattr__(self, item):
        return getattr(self._inner, item)


class _StandinLoader(importlib.abc.Loader):
    def create_module(self, spec):
        mod = _standin_module(spec.name)
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        _state["standins"].append(module.__name__)


def _after_import(name, module):
    if name in _state["patched"]:
        return
    _state["patched"].add(name)
    try:
        globals()[_HOOKED[name]](module)
    except Exception as e:  # never break the program's import
        _state["note"] = f"pogoro.accel could not patch {name}: {type(e).__name__}: {e}"
        print(_state["note"], file=sys.stderr)


def _save(obj, name, new):
    _state["saved"].append((obj, name, getattr(obj, name, _MISSING)))
    setattr(obj, name, new)


# -- torch ---------------------------------------------------------------------

def _pick(torch) -> str:
    mode = _state["mode"]
    if mode == "mps":
        return "mps"
    if mode == "cpu":
        return "cpu"
    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
    except Exception:
        pass
    return "cpu"


_FACTORIES = ("tensor", "as_tensor", "zeros", "ones", "empty", "full", "rand", "randn", "randint", "randperm",
              "arange", "linspace", "logspace", "eye", "zeros_like", "ones_like", "empty_like", "full_like",
              "rand_like", "randn_like", "randint_like", "empty_strided", "tril_indices", "triu_indices",
              "sparse_coo_tensor", "scalar_tensor", "from_file", "normal", "bartlett_window", "hann_window",
              "hamming_window", "blackman_window", "kaiser_window")
_NEW = ("new_tensor", "new_zeros", "new_ones", "new_empty", "new_full", "new_empty_strided")


def _patch_torch(torch):
    if _state["patched_torch"]:
        return
    _state["patched_torch"] = True
    target = _pick(torch)
    _state["device"] = target
    if _state["threads"] > 0:
        try:
            torch.set_num_threads(_state["threads"])
        except Exception:
            pass
    if target == "cuda":
        return  # a real GPU: change nothing
    # torch.compile: no Triton GPU backend to look for.
    os.environ.setdefault("TORCHINDUCTOR_TRITON_DISABLE_DEVICE_DETECTION", "1")
    cfg = sys.modules.get("torch._inductor.config")
    if cfg is not None:
        _save(cfg, "triton_disable_device_detection", True)
    tdev = torch.device(target)
    Device = torch.device

    def is_cuda(d):
        if isinstance(d, Device):
            return d.type == "cuda"
        if isinstance(d, str):
            return d.split(":", 1)[0].strip().lower() == "cuda"
        return False

    def map_dev(d, ints=False):
        if is_cuda(d) or (ints and isinstance(d, int) and not isinstance(d, bool)):
            return tdev
        return d

    def map_kw(kw):
        if "device" in kw:
            kw["device"] = map_dev(kw["device"], ints=True)
        return kw

    def wrap_factory(fn):
        def factory(*args, **kw):
            return fn(*args, **map_kw(kw))
        factory.__wrapped__ = fn
        factory.__name__ = getattr(fn, "__name__", "factory")
        factory.__doc__ = getattr(fn, "__doc__", None)
        return factory

    for name in _FACTORIES:
        if hasattr(torch, name):
            _save(torch, name, wrap_factory(getattr(torch, name)))
    Tensor = torch.Tensor
    for name in _NEW:
        if hasattr(Tensor, name):
            fn = getattr(Tensor, name)
            _save(Tensor, name, (lambda f: lambda self, *a, **kw: f(self, *a, **map_kw(kw)))(fn))

    def wrap_to(orig):
        def to(self, *args, **kw):
            if args and (isinstance(args[0], (str, Device)) or (isinstance(args[0], int) and not isinstance(args[0], bool))):
                args = (map_dev(args[0], ints=True),) + args[1:]
            return orig(self, *args, **map_kw(kw))
        to.__wrapped__ = orig
        return to

    _save(Tensor, "to", wrap_to(Tensor.to))
    _save(Tensor, "cuda", lambda self, device=None, non_blocking=False, memory_format=torch.preserve_format:
          self.to(tdev, non_blocking=non_blocking, memory_format=memory_format))
    if target == "cpu":
        _save(Tensor, "pin_memory", lambda self, *a, **kw: self)
        _save(Tensor, "is_pinned", lambda self, *a, **kw: False)
    # Lazy modules allow only listed methods on parameters not yet created.
    mixin = getattr(getattr(torch.nn, "parameter", None), "UninitializedTensorMixin", None)
    if mixin is not None and isinstance(getattr(mixin, "_allowed_methods", None), list):
        _save(mixin, "_allowed_methods", list(mixin._allowed_methods) + [Tensor.to, Tensor.cuda])
    Module = torch.nn.Module
    _save(Module, "to", wrap_to(Module.to))
    _save(Module, "cuda", lambda self, device=None: self.to(tdev))

    orig_load = torch.load

    def load(f, map_location=None, *args, **kw):
        if map_location is None or is_cuda(map_location):
            map_location = "cpu" if target == "cpu" else tdev
        elif isinstance(map_location, dict):
            map_location = {k: (target if is_cuda(v) else v) for k, v in map_location.items()}
        return orig_load(f, map_location, *args, **kw)
    load.__wrapped__ = orig_load
    _save(torch, "load", load)

    _patch_amp(torch, target)
    if _state["emulate"]:
        _emulate_cuda(torch, target)


def _amp_dtype(torch, target, asked):
    """What CUDA autocast becomes on `target`: a dtype, or None for full precision."""
    p = _state["precision"]
    if p == "fp32":
        return None
    if target == "mps":
        return asked or torch.float16
    if target == "xpu":
        return asked or torch.bfloat16
    if p == "bf16" or bf16_supported():
        return torch.bfloat16
    return None


def _patch_amp(torch, target):
    Base = torch.amp.autocast_mode.autocast

    class autocast(Base):
        """CUDA autocast mapped to this machine's device and fastest precision."""

        def __init__(self, device_type="cuda", dtype=None, enabled=True, cache_enabled=None):
            if str(device_type).split(":")[0] == "cuda":
                device_type = target if target != "xpu" else "xpu"
                dt = _amp_dtype(torch, target, dtype)
                if dt is None:
                    enabled, dt = False, (torch.bfloat16 if target == "cpu" else dtype)
                dtype = dt
            super().__init__(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    _save(torch, "autocast", autocast)
    _save(torch.amp, "autocast", autocast)
    _save(torch.amp.autocast_mode, "autocast", autocast)

    GS = torch.amp.GradScaler

    class GradScaler(GS):
        """Loss scaling only where float16 needs it: off on CPUs and XPUs (bfloat16
        or full precision), on for MPS."""

        def __init__(self, device="cuda", *args, **kw):
            if str(device).split(":")[0] == "cuda":
                device = target
                if target != "mps":
                    kw["enabled"] = False
            super().__init__(device, *args, **kw)

    _save(torch.amp, "GradScaler", GradScaler)
    cuda_amp = getattr(torch.cuda, "amp", None)
    if cuda_amp is not None:
        def cuda_autocast(enabled=True, dtype=torch.float16, cache_enabled=True):
            return autocast("cuda", dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)
        _save(cuda_amp, "autocast", cuda_autocast)
        _save(cuda_amp, "GradScaler", lambda *a, **kw: GradScaler("cuda", *a, **kw))


class _Event:
    def __init__(self, enable_timing=False, blocking=False, interprocess=False):
        self._t = None

    def record(self, stream=None):
        self._t = time.perf_counter()

    def synchronize(self):
        pass

    def wait(self, stream=None):
        pass

    def query(self):
        return True

    def elapsed_time(self, end):
        return ((end._t or 0.0) - (self._t or 0.0)) * 1000.0


class _Stream:
    def __init__(self, device=None, priority=0, **kw):
        self.device = device

    def synchronize(self):
        pass

    def wait_stream(self, other):
        pass

    def wait_event(self, event):
        pass

    def record_event(self, event=None):
        event = event or _Event()
        event.record()
        return event

    def query(self):
        return True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fresh(fn, name):
    def stub(*args, **kw):
        return fn(*args, **kw)
    stub.__name__ = stub.__qualname__ = name
    return stub


def _emulate_cuda(torch, target):
    cuda = torch.cuda
    name = {"cpu": "CPU", "mps": "Apple GPU (MPS)", "xpu": "Intel GPU (XPU)"}.get(target, target)
    dev_name = f"Pogoro CUDA fallback on {name}"
    avail, total = _mem_info()
    props = types.SimpleNamespace(name=dev_name, total_memory=total, major=8, minor=0,
                                  multi_processor_count=cpu_count(), is_integrated=True, uuid="pogoro-fallback")
    zero = lambda *a, **kw: 0  # noqa: E731
    noop = lambda *a, **kw: None  # noqa: E731
    stubs = {
        "is_available": lambda: True,
        "device_count": lambda: 1,
        "current_device": lambda: 0,
        "set_device": noop,
        "is_initialized": lambda: True,
        "init": noop,
        "synchronize": noop,
        "empty_cache": noop,
        "ipc_collect": noop,
        "get_device_name": lambda *a, **kw: dev_name,
        "get_device_capability": lambda *a, **kw: (8, 0),
        "get_device_properties": lambda *a, **kw: props,
        "get_arch_list": lambda: [],
        "is_bf16_supported": lambda *a, **kw: target != "cpu" or bf16_supported(),
        "memory_allocated": zero,
        "max_memory_allocated": zero,
        "memory_reserved": zero,
        "max_memory_reserved": zero,
        "reset_peak_memory_stats": noop,
        "reset_max_memory_allocated": noop,
        "reset_accumulated_memory_stats": noop,
        "memory_summary": lambda *a, **kw: f"{dev_name}: memory is the host's\n",
        "memory_stats": lambda *a, **kw: {},
        "mem_get_info": lambda *a, **kw: _mem_info(),
        "set_per_process_memory_fraction": noop,
        # torch.manual_seed calls these, so they seed the CPU generator directly.
        "manual_seed": lambda seed: torch.random.default_generator.manual_seed(int(seed)) and None,
        "manual_seed_all": lambda seed: torch.random.default_generator.manual_seed(int(seed)) and None,
        "get_rng_state": lambda *a, **kw: torch.random.default_generator.get_state(),
        "set_rng_state": lambda state, *a, **kw: torch.random.default_generator.set_state(state) and None,
        "get_rng_state_all": lambda: [torch.random.default_generator.get_state()],
        "set_rng_state_all": lambda states: states and torch.random.default_generator.set_state(states[0]) and None,
        "initial_seed": lambda: torch.random.default_generator.initial_seed(),
        "is_current_stream_capturing": lambda: False,
        "seed": noop,
        "seed_all": noop,
        "Event": _Event,
        "Stream": _Stream,
        "current_stream": lambda *a, **kw: _Stream(),
        "default_stream": lambda *a, **kw: _Stream(),
        "stream": lambda *a, **kw: contextlib.nullcontext(),
        "device": lambda *a, **kw: contextlib.nullcontext(),
        "set_stream": noop,
    }
    for attr, fn in stubs.items():
        if not isinstance(fn, type):
            fn = _fresh(fn, attr)  # one object per name: torch.compile keys rules by object
        if hasattr(cuda, attr):
            _save(cuda, attr, fn)
        else:
            _state["saved"].append((cuda, attr, _MISSING))
            setattr(cuda, attr, fn)
    # torch's own device-generic code asks torch.accelerator, which defers to
    # torch.cuda on a CUDA build: answer it with the real device, so torch
    # itself never reaches for CUDA.
    acc = getattr(torch, "accelerator", None)
    if acc is not None and hasattr(acc, "current_accelerator"):
        real = None if target == "cpu" else torch.device(target)
        _save(acc, "current_accelerator", _fresh(lambda check_available=False: real, "current_accelerator"))
        if hasattr(acc, "is_available"):
            _save(acc, "is_available", _fresh(lambda: real is not None, "is_available"))
        if hasattr(acc, "device_count"):
            _save(acc, "device_count", _fresh(lambda: 0 if real is None else 1, "device_count"))
    nvtx = getattr(cuda, "nvtx", None)
    if nvtx is not None:
        for attr in ("range_push", "range_pop", "mark"):
            if hasattr(nvtx, attr):
                _save(nvtx, attr, noop)
        if hasattr(nvtx, "range"):
            _save(nvtx, "range", lambda *a, **kw: contextlib.nullcontext())


# -- stand-ins for other CUDA libraries ---------------------------------------
#
# Each one loads only when the program imports its library, and only when
# this machine has no CUDA GPU (`_state["gpu"]` is False).

_CPU_NAME = "Pogoro CUDA fallback on CPU"


def _gpu_needed(what):
    return RuntimeError(f"{what} needs a real NVIDIA GPU and there is none here; "
                        "with Pogoro, run the job with gpu=True")


def _standin_module(name, probe=False):
    """The stand-in module for `name`, or (probe=True) whether there is one."""
    parts = name.split(".")
    root = parts[0]
    made = None
    if root == "cupy":
        if name.startswith("cupy.cuda"):
            if probe:
                return name in _cupy_cuda_names()
            return _cupy_cuda()[name]
        target = "numpy" + name[len("cupy"):]
        if probe:
            return _has_module(target)
        made = _Proxy(name, target, _np_wrap, extra=_cupy_extra() if name == "cupy" else None)
        made.__doc__ = "CuPy stand-in: NumPy on the CPU (pogoro.accel)."
    elif root == "cupyx":
        if name == "cupyx":
            if probe:
                return _has_module("numpy")
            made = types.ModuleType(name, "CuPy extras stand-in (pogoro.accel).")
            made.__dict__.update(_cupyx_extra())
        elif name == "cupyx.scipy" or name.startswith("cupyx.scipy."):
            target = "scipy" + name[len("cupyx.scipy"):]
            if probe:
                return _has_module(target)
            made = _Proxy(name, target, _np_wrap)
        else:
            return False if probe else None
    elif root == "flash_attn":
        if name not in ("flash_attn", "flash_attn.flash_attn_interface"):
            return False
        if probe:
            return _has_module("torch")
        made = types.ModuleType(name, "FlashAttention stand-in: PyTorch scaled_dot_product_attention (pogoro.accel).")
        made.__dict__.update(_flash_attn_api())
        made.__version__ = "2.7.0"
    elif root == "xformers":
        if name not in ("xformers", "xformers.ops", "xformers.ops.fmha", "xformers.ops.fmha.attn_bias"):
            return False
        if probe:
            return _has_module("torch")
        made = types.ModuleType(name, "xFormers stand-in: PyTorch scaled_dot_product_attention (pogoro.accel).")
        made.__dict__.update(LowerTriangularMask=_LowerTriangularMask)
        if name != "xformers":
            mea = _xformers_attention(None)
            made.__dict__.update(memory_efficient_attention=mea, memory_efficient_attention_forward=mea)
        else:
            made.__version__ = "0.0.28"
    return made if not probe else made is not None


def _has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class _Proxy(types.ModuleType):
    """A module that answers with another module's names, wrapping its
    functions (NumPy for CuPy, SciPy for cupyx.scipy)."""

    def __init__(self, name, target, wrap, extra=None):
        super().__init__(name)
        self.__dict__["_pgr_target"] = target
        self.__dict__["_pgr_wrap"] = wrap
        self.__dict__.update(extra or {})

    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        target = importlib.import_module(self.__dict__["_pgr_target"])
        try:
            value = getattr(target, attr)
        except AttributeError:
            raise AttributeError(f"module {self.__name__!r} has no attribute {attr!r} on the CPU fallback "
                                 f"({target.__name__} has none)") from None
        if isinstance(value, types.ModuleType):
            value = importlib.import_module(self.__name__ + "." + attr)
        elif callable(value) and not isinstance(value, type) and type(value).__name__ != "ufunc":
            value = self.__dict__["_pgr_wrap"](value)
        self.__dict__[attr] = value
        return value

    def __dir__(self):
        target = importlib.import_module(self.__dict__["_pgr_target"])
        return sorted(set(dir(target)) | set(self.__dict__))


# CuPy -------------------------------------------------------------------------

def _cp_ndarray():
    cls = _state.get("cp_ndarray")
    if cls is not None:
        return cls
    import numpy as np

    class ndarray(np.ndarray):
        """A NumPy array with CuPy's device methods (`get`, `set`, `device`)."""

        def get(self, stream=None, order="C", out=None, blocking=True):
            host = np.array(self.view(np.ndarray), order=order, copy=True)
            if out is not None:
                out[...] = host
                return out
            return host

        def set(self, arr, stream=None):
            self[...] = arr

        @property
        def device(self):
            return _cupy_cuda()["cupy.cuda"].Device(0)

        def __array_wrap__(self, arr, context=None, return_scalar=False):
            # CuPy returns 0-d arrays where NumPy returns scalars.
            return np.ndarray.__array_wrap__(self, arr, context, False)

        def __getitem__(self, key):
            out = np.ndarray.__getitem__(self, key)
            return np.asarray(out).view(type(self)) if isinstance(out, np.generic) else out

    ndarray.__module__ = "cupy"
    ndarray.__qualname__ = "ndarray"
    _state["cp_ndarray"] = ndarray
    return ndarray


def _to_cp(value):
    np = sys.modules.get("numpy")
    if np is None:
        return value
    cls = _cp_ndarray()
    if type(value) is np.ndarray:
        return value.view(cls)
    if isinstance(value, np.generic):
        return np.asarray(value).view(cls)
    if isinstance(value, tuple):
        items = [_to_cp(v) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    if isinstance(value, list):
        return [_to_cp(v) for v in value]
    return value


def _np_wrap(fn):
    def call(*args, **kw):
        return _to_cp(fn(*args, **kw))
    call.__name__ = getattr(fn, "__name__", "function")
    call.__qualname__ = call.__name__
    call.__doc__ = getattr(fn, "__doc__", None)
    call.__wrapped__ = fn
    return call


def _kernel(kind):
    class Kernel:
        def __init__(self, *args, **kw):
            raise _gpu_needed(f"CuPy {kind}")
    Kernel.__name__ = Kernel.__qualname__ = kind
    return Kernel


def _fuse(*args, **kw):
    if len(args) == 1 and callable(args[0]) and not kw:
        return args[0]
    return lambda fn: fn


def _cupy_extra():
    import numpy as np
    cls = _cp_ndarray()

    def asnumpy(a, stream=None, order="C", out=None, blocking=True):
        host = np.array(a.view(np.ndarray) if isinstance(a, np.ndarray) else a, order=order, copy=True)
        if out is not None:
            out[...] = host
            return out
        return host

    def get_array_module(*args):
        return sys.modules["cupy"] if any(isinstance(a, cls) for a in args) else np

    cuda = _cupy_cuda()["cupy.cuda"]
    return {
        "__version__": "13.3.0", "ndarray": cls, "asnumpy": asnumpy, "get_array_module": get_array_module,
        "is_available": lambda: True, "cuda": cuda,
        "get_default_memory_pool": cuda.get_default_memory_pool,
        "get_default_pinned_memory_pool": cuda.get_default_pinned_memory_pool,
        "RawKernel": _kernel("RawKernel"), "RawModule": _kernel("RawModule"),
        "ElementwiseKernel": _kernel("ElementwiseKernel"), "ReductionKernel": _kernel("ReductionKernel"),
        "fuse": _fuse, "memoize": lambda *a, **kw: (lambda fn: fn),
        "show_config": lambda *a, **kw: print(f"CuPy stand-in on {_CPU_NAME} (NumPy {np.__version__})"),
    }


def _cupyx_extra():
    import numpy as np

    def scatter_add(a, slices, value):
        np.add.at(a, slices, value)

    def rawkernel(*a, **kw):
        raise _gpu_needed("cupyx.jit")

    jit = types.ModuleType("cupyx.jit")
    jit.rawkernel = rawkernel
    profiler = types.ModuleType("cupyx.profiler")
    profiler.time_range = lambda *a, **kw: contextlib.nullcontext()
    return {"zeros_pinned": _np_wrap(np.zeros), "empty_pinned": _np_wrap(np.empty),
            "zeros_like_pinned": _np_wrap(np.zeros_like), "empty_like_pinned": _np_wrap(np.empty_like),
            "scatter_add": scatter_add, "jit": jit, "profiler": profiler}


def _cupy_cuda_names():
    return ("cupy.cuda", "cupy.cuda.runtime", "cupy.cuda.memory", "cupy.cuda.device", "cupy.cuda.stream",
            "cupy.cuda.nvtx")


def _cupy_cuda():
    mods = _state.get("cp_cuda")
    if mods is not None:
        return mods
    mods = {n: types.ModuleType(n, "CuPy CUDA stand-in (pogoro.accel).") for n in _cupy_cuda_names()}
    cuda, runtime, memory = mods["cupy.cuda"], mods["cupy.cuda.runtime"], mods["cupy.cuda.memory"]

    class CUDARuntimeError(RuntimeError):
        pass

    class OutOfMemoryError(MemoryError):
        pass

    class Device:
        compute_capability = "80"
        pci_bus_id = "0000:00:00.0"
        attributes = {}

        def __init__(self, device=None):
            self.id = 0 if device is None else int(device)

        def use(self):
            return self

        def synchronize(self):
            pass

        @property
        def mem_info(self):
            return _mem_info()

        def __int__(self):
            return self.id

        __index__ = __int__

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __repr__(self):
            return f"<CUDA Device {self.id}>"

    class Stream(_Stream):
        ptr = 0

        def __init__(self, null=False, non_blocking=False, ptds=False, **kw):
            super().__init__()

        def use(self):
            return self

    Stream.null = Stream(null=True)

    class Event(_Event):
        def __init__(self, block=False, disable_timing=False, interprocess=False):
            super().__init__()

    class MemoryPool:
        def __init__(self, allocator=None):
            self._limit = 0

        def malloc(self, size):
            raise _gpu_needed("CuPy device memory")

        def used_bytes(self):
            return 0

        def total_bytes(self):
            return 0

        def free_bytes(self):
            return 0

        def n_free_blocks(self):
            return 0

        def free_all_blocks(self, stream=None):
            pass

        def free_all_free(self):
            pass

        def set_limit(self, size=None, fraction=None):
            self._limit = int(size or 0)

        def get_limit(self):
            return self._limit

    pools = {"device": MemoryPool(), "pinned": MemoryPool()}
    noop = lambda *a, **kw: None  # noqa: E731
    avail, total = _mem_info()
    props = {"name": _CPU_NAME.encode(), "totalGlobalMem": total, "major": 8, "minor": 0,
             "multiProcessorCount": cpu_count(), "uuid": b"pogoro-fallback"}
    runtime.__dict__.update(
        CUDARuntimeError=CUDARuntimeError, is_hip=False, getDeviceCount=lambda: 1, getDevice=lambda: 0,
        setDevice=noop, deviceSynchronize=noop, getDeviceProperties=lambda i=0: dict(props),
        runtimeGetVersion=lambda: 12060, driverGetVersion=lambda: 12060, memGetInfo=lambda: _mem_info())
    memory.__dict__.update(MemoryPool=MemoryPool, PinnedMemoryPool=MemoryPool, OutOfMemoryError=OutOfMemoryError,
                           set_allocator=noop, set_pinned_memory_allocator=noop)
    mods["cupy.cuda.device"].__dict__.update(Device=Device, get_device_id=lambda: 0)
    mods["cupy.cuda.stream"].__dict__.update(Stream=Stream, Event=Event, get_current_stream=lambda *a: Stream.null,
                                              get_elapsed_time=lambda start, end: start.elapsed_time(end))
    mods["cupy.cuda.nvtx"].__dict__.update(RangePush=noop, RangePop=noop, Mark=noop)
    cuda.__dict__.update(
        Device=Device, Stream=Stream, Event=Event, MemoryPool=MemoryPool, PinnedMemoryPool=MemoryPool,
        get_current_stream=lambda *a: Stream.null, get_elapsed_time=lambda start, end: start.elapsed_time(end),
        get_device_id=lambda: 0, is_available=lambda: True, set_allocator=noop, set_pinned_memory_allocator=noop,
        get_default_memory_pool=lambda: pools["device"], get_default_pinned_memory_pool=lambda: pools["pinned"],
        runtime=runtime, memory=memory, device=mods["cupy.cuda.device"], stream=mods["cupy.cuda.stream"],
        nvtx=mods["cupy.cuda.nvtx"], CUDARuntimeError=CUDARuntimeError)
    _state["cp_cuda"] = mods
    return mods


# Attention (FlashAttention, xFormers) -----------------------------------------

def _attention(q, k, v, *, dropout_p=0.0, scale=None, causal=False, window=(-1, -1), alibi=None, softcap=0.0,
               bias=None, probs=False):
    """Attention on (batch, seq, heads, dim) tensors, as FlashAttention defines
    it (causal masks aligned to the bottom right), through PyTorch."""
    import torch
    import torch.nn.functional as F
    heads, kv_heads = q.shape[2], k.shape[2]
    if kv_heads != heads:
        k = k.repeat_interleave(heads // kv_heads, dim=2)
        v = v.repeat_interleave(heads // kv_heads, dim=2)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    sq, sk = q.shape[-2], k.shape[-2]
    left, right = (int(window[0]), int(window[1])) if window is not None else (-1, -1)
    if causal:
        right = 0
    mask = bias
    if left >= 0 or right >= 0 or alibi is not None:
        i = torch.arange(sq, device=q.device).unsqueeze(1) + (sk - sq)
        j = torch.arange(sk, device=q.device).unsqueeze(0)
        keep = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
        if right >= 0:
            keep &= j <= i + right
        if left >= 0:
            keep &= j >= i - left
        add = torch.zeros(sq, sk, dtype=q.dtype, device=q.device).masked_fill(~keep, float("-inf"))
        if alibi is not None:  # slopes (heads,) or (batch, heads)
            slopes = alibi.to(q.dtype).reshape(alibi.shape[0] if alibi.dim() == 2 else 1, heads, 1, 1)
            add = add - slopes * (i - j).abs().to(q.dtype)
        mask = add if mask is None else mask + add
    if not softcap and not probs:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, scale=scale)
        return out.transpose(1, 2), None, None
    s = (q @ k.transpose(-2, -1)) * (scale if scale is not None else q.shape[-1] ** -0.5)
    if softcap:
        s = softcap * torch.tanh(s / softcap)
    if mask is not None:
        s = s + mask
    lse = torch.logsumexp(s.float(), dim=-1)
    p = torch.softmax(s.float(), dim=-1).to(q.dtype)
    if dropout_p:
        p = F.dropout(p, dropout_p)
    return (p @ v).transpose(1, 2), lse, p


def _flash_attn_api():
    def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
                        softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False, **kw):
        out, lse, p = _attention(q, k, v, dropout_p=dropout_p, scale=softmax_scale, causal=causal,
                                 window=window_size, alibi=alibi_slopes, softcap=softcap, probs=return_attn_probs)
        return (out, lse, p) if return_attn_probs else out

    def flash_attn_qkvpacked_func(qkv, *args, **kw):
        q, k, v = qkv.unbind(2)
        return flash_attn_func(q, k, v, *args, **kw)

    def flash_attn_kvpacked_func(q, kv, *args, **kw):
        k, v = kv.unbind(2)
        return flash_attn_func(q, k, v, *args, **kw)

    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
                               dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0,
                               alibi_slopes=None, deterministic=False, return_attn_probs=False, **kw):
        import torch
        if kw.get("block_table") is not None:
            raise _gpu_needed("FlashAttention paged KV cache (block_table)")
        cq, ck = [int(x) for x in cu_seqlens_q.tolist()], [int(x) for x in cu_seqlens_k.tolist()]
        outs = []
        for b in range(len(cq) - 1):
            slopes = alibi_slopes[b] if alibi_slopes is not None and alibi_slopes.dim() == 2 else alibi_slopes
            out, _, _ = _attention(q[cq[b]:cq[b + 1]].unsqueeze(0), k[ck[b]:ck[b + 1]].unsqueeze(0),
                                   v[ck[b]:ck[b + 1]].unsqueeze(0), dropout_p=dropout_p, scale=softmax_scale,
                                   causal=causal, window=window_size, alibi=slopes, softcap=softcap)
            outs.append(out[0])
        out = torch.cat(outs, dim=0)
        return (out, None, None) if return_attn_probs else out

    def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None, *args, **kw):
        q, k, v = qkv.unbind(1)
        return flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, *args, **kw)

    def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
                                        *args, **kw):
        k, v = kv.unbind(1)
        return flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *args, **kw)

    def flash_attn_with_kvcache(*a, **kw):
        raise _gpu_needed("FlashAttention flash_attn_with_kvcache")

    return {f.__name__: f for f in (flash_attn_func, flash_attn_qkvpacked_func, flash_attn_kvpacked_func,
                                    flash_attn_varlen_func, flash_attn_varlen_qkvpacked_func,
                                    flash_attn_varlen_kvpacked_func, flash_attn_with_kvcache)}


class _LowerTriangularMask:
    """xFormers' causal mask (top-left aligned)."""

    def __init__(self, *args, **kw):
        pass

    def materialize(self, shape, dtype=None, device=None):
        import torch
        dtype = dtype or torch.float32
        full = torch.full(shape[-2:], float("-inf"), dtype=dtype, device=device)
        return torch.triu(full, diagonal=1).expand(shape)


_LowerTriangularMask.__name__ = _LowerTriangularMask.__qualname__ = "LowerTriangularMask"


def _xformers_attention(real):
    """xFormers memory_efficient_attention on (batch, seq, heads, dim) or
    (batch, seq, dim) tensors, through PyTorch."""
    def memory_efficient_attention(query, key, value, attn_bias=None, p=0.0, scale=None, *, op=None,
                                   output_dtype=None, **kw):
        import torch
        import torch.nn.functional as F
        dims = query.dim()
        if dims == 3:
            query, key, value = (t.unsqueeze(2) for t in (query, key, value))
        elif dims == 5:  # (batch, seq, groups, heads, dim)
            b, m, g, h, d = query.shape
            query, key, value = (t.reshape(t.shape[0], t.shape[1], g * h, t.shape[-1]) for t in (query, key, value))
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
        causal, mask = False, None
        if attn_bias is not None:
            if isinstance(attn_bias, torch.Tensor):
                mask = attn_bias.unsqueeze(1) if dims == 3 and attn_bias.dim() == 3 else attn_bias
                mask = mask.to(q.dtype)
            elif type(attn_bias).__name__ == "LowerTriangularMask":
                causal = True
            elif hasattr(attn_bias, "materialize"):
                shape = (q.shape[0], q.shape[1], q.shape[2], k.shape[2])
                mask = attn_bias.materialize(shape, dtype=q.dtype, device=q.device)
            else:
                raise _gpu_needed(f"xFormers attention bias {type(attn_bias).__name__}")
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p, is_causal=causal, scale=scale)
        out = out.transpose(1, 2)
        if dims == 3:
            out = out.squeeze(2)
        elif dims == 5:
            out = out.reshape(b, m, g, h, -1)
        return out.to(output_dtype) if output_dtype is not None else out
    memory_efficient_attention.__wrapped__ = real
    return memory_efficient_attention


def _patch_xformers(mod):
    if _state["gpu"] or getattr(mod, "__file__", None) is None:
        return
    for attr in ("memory_efficient_attention", "memory_efficient_attention_forward"):
        if hasattr(mod, attr):
            _save(mod, attr, _xformers_attention(getattr(mod, attr)))


# Numba, ONNX Runtime, Faiss, NVML ------------------------------------------------

def _patch_numba(numba):
    """Numba reads NUMBA_ENABLE_CUDASIM when it loads; enable() set it, and this
    rereads it when numba was imported before enable()."""
    if _state["gpu"]:
        return
    cfg = getattr(getattr(numba, "core", None), "config", None)
    if cfg is not None and not getattr(cfg, "ENABLE_CUDASIM", 0) and hasattr(cfg, "reload_config"):
        os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
        cfg.reload_config()


_GPU_PROVIDERS = ("CUDAExecutionProvider", "TensorrtExecutionProvider", "NvTensorRTRTXExecutionProvider")


def _cpu_providers(providers, options):
    """ONNX Runtime providers without the NVIDIA ones, ending with the CPU provider."""
    if providers is None:
        return ["CPUExecutionProvider"], None
    names = [p[0] if isinstance(p, (tuple, list)) else p for p in providers]
    keep = [i for i, n in enumerate(names) if n not in _GPU_PROVIDERS]
    out = [providers[i] for i in keep]
    opts = [options[i] for i in keep] if options is not None else None
    if "CPUExecutionProvider" not in [names[i] for i in keep]:
        out.append("CPUExecutionProvider")
        if opts is not None:
            opts.append({})
    return out, opts


def _patch_onnxruntime(ort):
    if _state["gpu"]:
        return
    cls = getattr(ort, "InferenceSession", None)
    if cls is None:
        return
    init = cls.__init__

    def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
        providers, provider_options = _cpu_providers(providers, provider_options)
        init(self, path_or_bytes, sess_options, providers, provider_options, **kw)
    __init__.__wrapped__ = init
    _save(cls, "__init__", __init__)
    if hasattr(cls, "set_providers"):
        set_providers = cls.set_providers

        def set_cpu_providers(self, providers=None, provider_options=None):
            providers, provider_options = _cpu_providers(providers, provider_options)
            return set_providers(self, providers, provider_options)
        _save(cls, "set_providers", set_cpu_providers)


def _patch_faiss(faiss):
    """GPU indexes become CPU ones: moving an index to a GPU keeps it on the CPU."""
    if _state["gpu"] or not hasattr(faiss, "IndexFlatL2"):
        return

    class StandardGpuResources:
        def __getattr__(self, name):
            return lambda *a, **kw: None

    def same(index, *a, **kw):
        return index

    def to_gpu(res, device, index, *a, **kw):
        return index

    metric_l2 = getattr(faiss, "METRIC_L2", 1)
    gpu = {
        "StandardGpuResources": StandardGpuResources,
        "index_cpu_to_gpu": to_gpu,
        "index_cpu_to_gpu_multiple": lambda resources, devices, index, *a, **kw: index,
        "index_cpu_to_gpus_list": same,
        "index_cpu_to_all_gpus": same,
        "index_gpu_to_cpu": same,
        "GpuIndexFlatL2": lambda res, d, *a, **kw: faiss.IndexFlatL2(d),
        "GpuIndexFlatIP": lambda res, d, *a, **kw: faiss.IndexFlatIP(d),
        "GpuIndexIVFFlat": lambda res, d, nlist, metric=metric_l2, *a, **kw: faiss.IndexIVFFlat(
            faiss.IndexFlat(d, metric), d, nlist, metric),
    }
    for attr, fn in gpu.items():
        _save(faiss, attr, fn)


def _patch_nvml(nvml):
    """NVML (pynvml) describes the emulated device instead of failing to load."""
    if _state["gpu"]:
        return
    noop = lambda *a, **kw: None  # noqa: E731

    def memory(handle=None, *a):
        avail, total = _mem_info()
        return types.SimpleNamespace(total=total, free=avail, used=max(0, total - avail), reserved=0)

    stubs = {
        "nvmlInit": noop, "nvmlInitWithFlags": noop, "nvmlShutdown": noop,
        "nvmlDeviceGetCount": lambda: 1,
        "nvmlDeviceGetHandleByIndex": lambda i: types.SimpleNamespace(index=int(i)),
        "nvmlDeviceGetIndex": lambda h: 0,
        "nvmlDeviceGetName": lambda h: _CPU_NAME,
        "nvmlDeviceGetUUID": lambda h: "GPU-pogoro-fallback",
        "nvmlDeviceGetMemoryInfo": memory,
        "nvmlDeviceGetUtilizationRates": lambda h: types.SimpleNamespace(gpu=0, memory=0),
        "nvmlDeviceGetTemperature": lambda h, sensor=0: 0,
        "nvmlDeviceGetPowerUsage": lambda h: 0,
        "nvmlDeviceGetCudaComputeCapability": lambda h: (8, 0),
        "nvmlDeviceGetComputeRunningProcesses": lambda h: [],
        "nvmlSystemGetDriverVersion": lambda: "560.00",
        "nvmlSystemGetCudaDriverVersion": lambda: 12060,
    }
    for attr, fn in stubs.items():
        _save(nvml, attr, fn)


# NVIDIA DALI -------------------------------------------------------------------

def _patch_dali(dali):
    """CPU-only pipelines: operators asked for the GPU use their CPU version,
    `.gpu()` keeps data on the CPU, and the GPU-only video reader is replaced by
    a CPU one."""
    if _state["gpu"]:
        return
    ops = importlib.import_module("nvidia.dali.ops")
    pipeline = importlib.import_module("nvidia.dali.pipeline")
    data_node = importlib.import_module("nvidia.dali.data_node")
    try:
        cpu_ops = set(importlib.import_module("nvidia.dali.ops._registry").cpu_ops())
    except (ImportError, AttributeError):
        cpu_ops = None
    cpu_only = None  # no GPU: DALI uses neither the GPU nor the CUDA runtime
    Pipeline = pipeline.Pipeline
    init = Pipeline.__init__

    def pipeline_init(self, *args, **kw):
        if len(args) >= 3:
            args = args[:2] + (cpu_only,) + args[3:]
        else:
            kw["device_id"] = cpu_only
        init(self, *args, **kw)
    _save(Pipeline, "__init__", pipeline_init)
    reader_meta, epoch_size = Pipeline.reader_meta, getattr(Pipeline, "epoch_size", None)

    def meta(self, name=None):
        if name is not None and name in _state.setdefault("dali_readers", {}):
            return _state["dali_readers"][name].meta()
        return reader_meta(self, name) if name is not None else reader_meta(self)
    _save(Pipeline, "reader_meta", meta)
    if epoch_size is not None:
        def epoch(self, name=None):
            if name is not None and name in _state.setdefault("dali_readers", {}):
                return _state["dali_readers"][name].meta()["epoch_size"]
            return epoch_size(self, name) if name is not None else epoch_size(self)
        _save(Pipeline, "epoch_size", epoch)
    _save(data_node.DataNode, "gpu", lambda self: self)

    Meta = getattr(ops, "_DaliOperatorMeta", type(getattr(ops, "Resize", object)))

    def make(cls, *args, **kw):
        if kw.get("device") in ("gpu", "mixed"):
            schema = getattr(cls, "schema_name", cls.__name__)
            if schema in ("readers__Video", "VideoReader") and (cpu_ops is None or schema not in cpu_ops):
                return _DaliVideo(dali, kw)
            if cpu_ops is None or schema in cpu_ops:
                kw["device"] = "cpu"
        return type.__call__(cls, *args, **kw)
    if Meta is not type:
        _save(Meta, "__call__", make)
    source = getattr(ops, "ExternalSource", None)
    if source is not None:
        source_init = source.__init__

        def external_source_init(self, *args, **kw):
            if kw.get("device") == "gpu":
                kw["device"] = "cpu"
            source_init(self, *args, **kw)
        _save(source, "__init__", external_source_init)


def _read_video(path):
    """Every frame of a video as RGB (height, width, 3) uint8 arrays, and its
    frame rate, with PyAV or else OpenCV."""
    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        with av.open(path) as c:
            stream = c.streams.video[0]
            rate = float(stream.average_rate or stream.guessed_rate or 0) or 0.0
            return [f.to_ndarray(format="rgb24") for f in c.decode(stream)], rate
    try:
        import cv2
    except ImportError:
        raise RuntimeError("reading video on the CPU needs PyAV or OpenCV: add av or opencv-python-headless "
                           "to the job's packages") from None
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    rate, frames = float(cap.get(cv2.CAP_PROP_FPS) or 0.0), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, rate


class _VideoSequences:
    """The DALI video reader's sequences, read on the CPU: for each file,
    `sequence_length` frames `stride` apart, starting every `step` frames."""

    def __init__(self, files, labels, sequence_length, step=-1, stride=1, shard_id=0, num_shards=1,
                 shuffle=False, seed=None, pad_last=False):
        if not files:
            raise ValueError("the video reader has no files")
        self.files, self.labels = list(files), labels
        self.length, self.stride = int(sequence_length), max(1, int(stride))
        self.step = int(step) if step and int(step) > 0 else self.length
        self.shard, self.shards, self.shuffle = int(shard_id), max(1, int(num_shards)), bool(shuffle)
        self.seed = seed
        self._index = None
        self._cache = (None, None, 0.0)

    def _frames(self, i):
        if self._cache[0] != i:
            frames, rate = _read_video(self.files[i])
            self._cache = (i, frames, rate)
        return self._cache[1], self._cache[2]

    def index(self):
        if self._index is None:
            span = (self.length - 1) * self.stride + 1
            seqs = []
            for i in range(len(self.files)):
                n = len(self._frames(i)[0])
                seqs += [(i, start) for start in range(0, n - span + 1, self.step)]
            per = -(-len(seqs) // self.shards)
            self._index = seqs[self.shard * per:(self.shard + 1) * per]
        return self._index

    def __len__(self):
        return len(self.index())

    def read(self, k):
        """(frames, label, first frame number, timestamps) of sequence k."""
        import numpy as np
        i, start = self.index()[k]
        frames, rate = self._frames(i)
        idx = [start + j * self.stride for j in range(self.length)]
        stamps = np.array([x / rate if rate else 0.0 for x in idx], dtype=np.float32)
        label = self.labels[i] if self.labels else i
        return np.stack([frames[x] for x in idx]), label, start, stamps


class _DaliVideo:
    """fn.readers.video on the CPU: the same outputs (frames as (F, H, W, C),
    then labels, frame numbers and timestamps when asked for), fed through
    fn.external_source."""

    def __init__(self, dali, kw):
        self.dali = dali
        kw = {k: v for k, v in kw.items() if not k.startswith("_")}
        files, labels = _video_files(kw)
        self.with_label = kw.get("labels") is not None or bool(kw.get("file_root")) or bool(kw.get("file_list"))
        self.frame_num, self.timestamps = bool(kw.get("enable_frame_num")), bool(kw.get("enable_timestamps"))
        dtypes = importlib.import_module("nvidia.dali.types")
        self.as_float = bool(kw.get("normalized")) or kw.get("dtype") in (getattr(dtypes, "FLOAT", object()),)
        self.normalized = bool(kw.get("normalized"))
        kind = kw.get("image_type")
        if kind is not None and kind != getattr(dtypes, "RGB", kind):
            raise _gpu_needed(f"the DALI video reader with image_type={kind}")
        self.seqs = _VideoSequences(files, labels, kw["sequence_length"], kw.get("step", -1), kw.get("stride", 1),
                                    kw.get("shard_id", 0), kw.get("num_shards", 1), kw.get("random_shuffle", False),
                                    kw.get("seed"))
        self.name = kw.get("name")
        if self.name:
            _state.setdefault("dali_readers", {})[self.name] = self
        self.order, self.pos, self.epoch, self.batch = None, 0, 0, 1
        if not len(self.seqs):
            raise ValueError("the video reader found no sequence of sequence_length frames in its files")

    def meta(self):
        n = len(self.seqs)
        return {"epoch_size": n, "epoch_size_padded": n, "number_of_shards": self.seqs.shards,
                "shard_id": self.seqs.shard, "pad_last_batch": False, "stick_to_shard": False}

    def __call__(self, *inputs, **kw):
        fn = importlib.import_module("nvidia.dali.fn")
        pipe = importlib.import_module("nvidia.dali.pipeline").Pipeline.current()
        self.batch = int(getattr(pipe, "max_batch_size", None) or getattr(pipe, "batch_size", 1) or 1)
        n = 1 + self.with_label + self.frame_num + self.timestamps
        out = fn.external_source(source=self._next, num_outputs=n, batch=True)
        return out[0] if n == 1 else list(out)

    def _next(self):
        """The next full batch. Like DALI's readers it never ends: an epoch's
        last batch is filled from the next one, and iterators stop by the size
        `reader_meta` gives."""
        import numpy as np
        import random
        total = len(self.seqs)
        cols = [[], [], [], []]
        for _ in range(self.batch):
            if self.order is None or self.pos >= total:
                if self.order is not None:
                    self.epoch += 1
                self.order, self.pos = list(range(total)), 0
                if self.seqs.shuffle:
                    random.Random((self.seqs.seed or 0) + self.epoch).shuffle(self.order)
            frames, label, start, stamps = self.seqs.read(self.order[self.pos])
            self.pos += 1
            if self.as_float:
                frames = frames.astype(np.float32) / (255.0 if self.normalized else 1.0)
            cols[0].append(frames)
            cols[1].append(np.array([label], dtype=np.int32))
            cols[2].append(np.array([start], dtype=np.int32))
            cols[3].append(stamps)
        keep = [True, self.with_label, self.frame_num, self.timestamps]
        out = tuple(c for c, k in zip(cols, keep) if k)
        return out[0] if len(out) == 1 else out


def _video_files(kw):
    """(files, labels) from the video reader's filenames, labels, file_root or file_list."""
    names = kw.get("filenames")
    if isinstance(names, str):
        names = [names]
    if names:
        labels = kw.get("labels")
        return list(names), (list(labels) if labels else None)
    root = kw.get("file_root")
    if root:
        files, labels = [], []
        for label, sub in enumerate(sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))):
            for f in sorted(os.listdir(os.path.join(root, sub))):
                files.append(os.path.join(root, sub, f))
                labels.append(label)
        return files, labels
    listing = kw.get("file_list")
    if listing:
        files, labels = [], []
        with open(listing) as f:
            for line in f:
                parts = line.split()
                if parts:
                    files.append(parts[0])
                    labels.append(int(parts[1]) if len(parts) > 1 else 0)
        return files, labels
    raise ValueError("the video reader needs filenames, file_root or file_list")


# nvidia-smi ---------------------------------------------------------------------

_SMI = r'''import os, sys
NAME = %r
def mem():
    vals = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            vals[k] = int(v.split()[0]) // 1024
    except (OSError, ValueError):
        pass
    total = vals.get("MemTotal", 0)
    free = vals.get("MemAvailable", vals.get("MemFree", 0))
    return total, total - free, free
total, used, free = mem()
F = {"name": (NAME, ""), "gpu_name": (NAME, ""), "index": ("0", ""), "count": ("1", ""),
     "uuid": ("GPU-pogoro-fallback", ""), "gpu_uuid": ("GPU-pogoro-fallback", ""),
     "memory.total": (str(total), " MiB"), "memory.used": (str(used), " MiB"), "memory.free": (str(free), " MiB"),
     "utilization.gpu": ("0", " %%"), "utilization.memory": ("0", " %%"), "driver_version": ("560.00", ""),
     "compute_cap": ("8.0", ""), "temperature.gpu": ("0", ""), "power.draw": ("0.00", " W"),
     "pci.bus_id": ("00000000:00:00.0", "")}
args = sys.argv[1:]
query = [a.split("=", 1)[1] for a in args if a.startswith(("--query-gpu=", "--query="))]
fmt = [a.split("=", 1)[1] for a in args if a.startswith("--format=")]
if any(a in ("-L", "--list-gpus") for a in args):
    print("GPU 0: %%s (UUID: GPU-pogoro-fallback)" %% NAME)
elif query:
    fields = [f.strip() for f in query[0].split(",") if f.strip()]
    opts = set(fmt[0].split(",")) if fmt else {"csv"}
    vals = [F.get(f, ("[N/A]", "")) for f in fields]
    if "noheader" not in opts:
        print(", ".join(f + (" [%%s]" %% v[1].strip() if v[1] and "nounits" not in opts else "") for f, v in zip(fields, vals)))
    print(", ".join(v[0] + ("" if "nounits" in opts else v[1]) for v in vals))
else:
    print("+-----------------------------------------------------------------------------+")
    print("| NVIDIA-SMI 560.00       Driver Version: 560.00       CUDA Version: 12.6     |")
    print("|-------------------------------+----------------------+----------------------+")
    print("| GPU  Name                                         Memory-Usage   GPU-Util  |")
    print("|  0   %%-40s %%7dMiB / %%7dMiB    0%%%%  |" %% (NAME[:40], used, total))
    print("+-----------------------------------------------------------------------------+")
'''


def _install_smi(directory):
    """In a job on the CUDA fallback: an `nvidia-smi` on PATH that describes the
    emulated device, unless the image has a real one."""
    import shutil
    path = os.path.join(directory, "nvidia-smi")
    if shutil.which("nvidia-smi") not in (None, path):
        return
    if not os.path.exists(path):
        tmp = path + f".{os.getpid()}"
        with open(tmp, "w") as f:
            f.write("#!" + sys.executable + "\n" + _SMI % _CPU_NAME)
        os.chmod(tmp, 0o755)
        os.replace(tmp, path)
    if directory not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")


# -- sitecustomize -------------------------------------------------------------

def _run_as_sitecustomize():
    """When this file is a job's sitecustomize.py: turn the fallback on as the
    environment says, then run the image's own sitecustomize, if it has one."""
    here = os.path.dirname(os.path.abspath(__file__))
    if (os.environ.get("PGR_ACCEL") or "").strip().lower() not in ("", "off", "0"):
        try:
            enable()
            if _state["enabled"] and _state["emulate"] and not _state["gpu"]:
                _install_smi(here)
        except Exception as e:
            print(f"pogoro.accel: {type(e).__name__}: {e}", file=sys.stderr)
    path = [p for p in sys.path if os.path.abspath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", path)
    if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        globals()["chained"] = mod


if __name__ == "sitecustomize":
    _run_as_sitecustomize()
