"""Faster CPU inference: export a PyTorch model to ONNX and run it with ONNX Runtime.

    from pogoro import export

    export.to_onnx(model, (torch.randn(1, 3, 224, 224),), "model.onnx")
    session = export.onnx_session("model.onnx")
    scores = session.run(None, {"input": batch_as_numpy})[0]

A CPU job that only predicts often runs faster from ONNX Runtime than from
PyTorch, and the job then needs only `onnxruntime` and `numpy`, not torch.
`onnx_session` uses Intel's OpenVINO through ONNX Runtime when it is installed
(the `onnxruntime-openvino` package), else ONNX Runtime's own CPU code, and
sets its thread count to the CPUs the job may use. Measure both on your model:
which is faster depends on the model and the CPU.

Every dependency is optional and imported only when used: `to_onnx` needs
`torch` and `onnx` (and `onnxscript` for recent torch versions);
`onnx_session` needs `onnxruntime` or `onnxruntime-openvino`.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Union

__all__ = ["ExportError", "to_onnx", "onnx_session", "pick_providers", "OPENVINO", "CPU"]

OPENVINO = "OpenVINOExecutionProvider"
CPU = "CPUExecutionProvider"


class ExportError(RuntimeError):
    """A needed package is missing, or the export failed."""


def _need(module: str, install: str) -> Any:
    try:
        return __import__(module)
    except ImportError:
        raise ExportError(f"this needs {module}: pip install {install}") from None


def to_onnx(model: Any, example_inputs: Union[Any, Sequence[Any]], path: Union[str, "os.PathLike[str]"], *,
            input_names: Optional[Sequence[str]] = None, output_names: Optional[Sequence[str]] = None,
            dynamic_batch: bool = True, opset: Optional[int] = None) -> str:
    """Write `model` to `path` as ONNX and return the path.

    `example_inputs` is one tensor or a tuple of tensors, shaped like real
    input (the batch size does not matter when `dynamic_batch` is True, the
    default, so the file takes any batch size). Inputs are named "input",
    "input_1", ... and outputs "output", ... unless you name them. The model
    is put in eval mode first."""
    torch = _need("torch", "torch")
    _need("onnx", "onnx")
    args = tuple(example_inputs) if isinstance(example_inputs, (tuple, list)) else (example_inputs,)
    if not args:
        raise ValueError("example_inputs needs at least one tensor")
    ins = list(input_names) if input_names else ["input" if i == 0 else f"input_{i}" for i in range(len(args))]
    if len(ins) != len(args):
        raise ValueError("give one input name per example input")
    model.eval()
    with torch.no_grad():
        out = model(*args)
    n_out = len(out) if isinstance(out, (tuple, list)) else 1
    outs = list(output_names) if output_names else ["output" if i == 0 else f"output_{i}" for i in range(n_out)]
    kwargs: Dict[str, Any] = {"input_names": ins, "output_names": outs}
    if dynamic_batch:
        kwargs["dynamic_axes"] = {name: {0: "batch"} for name in ins + outs}
    if opset is not None:
        kwargs["opset_version"] = int(opset)
    target = os.fspath(path)
    try:
        with torch.no_grad():
            torch.onnx.export(model, args, target, **kwargs)
    except ImportError as e:  # recent torch exports through onnxscript
        raise ExportError(f"the export needs another package ({e}): pip install onnxscript") from None
    except Exception as e:  # noqa: BLE001 - the exporter raises many types
        raise ExportError(f"the model could not be exported to ONNX: {e}") from e
    return target


def pick_providers(available: Sequence[str], prefer: Optional[Sequence[str]] = None) -> List[str]:
    """The execution providers to ask ONNX Runtime for, best first: OpenVINO
    when present, then the plain CPU one. `prefer` replaces that order."""
    order = list(prefer) if prefer else [OPENVINO, CPU]
    chosen = [p for p in order if p in available]
    if CPU in available and CPU not in chosen:
        chosen.append(CPU)
    if not chosen:
        raise ExportError("ONNX Runtime offers no CPU execution provider here")
    return chosen


def _cpus() -> int:
    try:
        from .accel import cpu_count
        return int(cpu_count())
    except Exception:  # noqa: BLE001 - fall back to what the OS says
        affinity = getattr(os, "sched_getaffinity", None)  # Linux only
        try:
            return len(affinity(0)) if affinity is not None else (os.cpu_count() or 1)
        except OSError:
            return os.cpu_count() or 1


def onnx_session(path: Union[str, "os.PathLike[str]"], *, threads: Optional[int] = None,
                 prefer: Optional[Sequence[str]] = None) -> Any:
    """An `onnxruntime.InferenceSession` for `path`, on OpenVINO when it is
    installed and otherwise ONNX Runtime's CPU code, with all graph
    optimizations on and `threads` (default: the CPUs this process may use)
    threads. `session.get_providers()` says which one runs it."""
    ort = _need("onnxruntime", "onnxruntime (or onnxruntime-openvino)")
    target = os.fspath(path)
    if not os.path.exists(target):
        raise FileNotFoundError(target)
    n = int(threads) if threads else _cpus()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, n)
    opts.inter_op_num_threads = 1
    providers: List[Any] = []
    for name in pick_providers(ort.get_available_providers(), prefer):
        if name == OPENVINO:
            providers.append((OPENVINO, {"device_type": "CPU", "num_of_threads": str(max(1, n))}))
        else:
            providers.append(name)
    return ort.InferenceSession(target, sess_options=opts, providers=providers)
