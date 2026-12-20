#!/usr/bin/env python3
"""Measure CPU inference throughput of ResNet-18 and ResNet-50 with PyTorch
(and ONNX Runtime when it is installed). Prints a markdown table; the numbers
in docs/cpu-throughput.md came from this script.

    python3 scripts/cpu-throughput.py [--threads 1 4] [--seconds 6] [--onnx]

Random weights: the speed does not depend on them. Needs torch; torchvision
is used when present, else a local ResNet definition of the same shape.
"""

import argparse
import os
import platform
import tempfile
import time


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def build(name):
    import torchvision
    return getattr(torchvision.models, name)(weights=None)


def bench(fn, batch, seconds, rounds=5):
    """Best of `rounds` timings of `seconds / rounds` each: on a shared machine
    the best round is the one least slowed by other work."""
    for _ in range(3):
        fn()
    best = 0.0
    for _ in range(rounds):
        n, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds / rounds:
            fn()
            n += 1
        best = max(best, n * batch / (time.perf_counter() - start))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, os.cpu_count() or 1])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--models", nargs="+", default=["resnet18", "resnet50"])
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--onnx", action="store_true", help="also time ONNX Runtime (fp32)")
    a = ap.parse_args()

    import torch
    print(f"CPU: {cpu_model()}, {os.cpu_count()} CPUs; torch {torch.__version__}; "
          f"load average before: {os.getloadavg()[0]:.2f}")
    print()
    print("| model | runtime | precision | threads | batch | images/s | images/s per core |")
    print("|---|---|---|---|---|---|---|")
    for name in a.models:
        model = build(name).eval().to(memory_format=torch.channels_last)
        onnx_path = None
        if a.onnx:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
            from pogoro import export
            onnx_path = os.path.join(tempfile.mkdtemp(), name + ".onnx")
            export.to_onnx(model, torch.randn(1, 3, 224, 224), onnx_path)
        for threads in a.threads:
            torch.set_num_threads(threads)
            for batch in a.batches:
                x = torch.randn(batch, 3, 224, 224).to(memory_format=torch.channels_last)
                for precision in ("fp32", "bf16"):
                    def run():
                        with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16,
                                                                    enabled=precision == "bf16"):
                            model(x)
                    ips = bench(run, batch, a.seconds)
                    print(f"| {name} | torch | {precision} | {threads} | {batch} | {ips:.1f} | {ips / threads:.1f} |",
                          flush=True)
                if onnx_path:
                    from pogoro import export
                    import numpy as np
                    import onnxruntime
                    xn = np.random.randn(batch, 3, 224, 224).astype("float32")
                    for provider in (export.OPENVINO, export.CPU):
                        if provider not in onnxruntime.get_available_providers():
                            continue
                        s = export.onnx_session(onnx_path, threads=threads, prefer=[provider])
                        ips = bench(lambda: s.run(None, {"input": xn}), batch, a.seconds)
                        rt = "onnxruntime-" + ("openvino" if provider == export.OPENVINO else "cpu")
                        print(f"| {name} | {rt} | fp32 | {threads} | {batch} | {ips:.1f} | {ips / threads:.1f} |",
                              flush=True)


if __name__ == "__main__":
    main()
