# CPU inference throughput

How many images (or video frames) per second one CPU core classifies with
ResNet-18 and ResNet-50 at 224x224, measured to size CPU jobs before they are
sent. `examples/video_batch.py` uses the batch-8 PyTorch rows of the
four-thread table as its estimate table, since its jobs get 4 CPUs.

## Machine and software

- CPU: Intel Xeon Processor @ 2.30GHz (a cloud VM of the Sapphire Rapids
  generation: AVX-512, AVX512-BF16 and AMX), 4 vCPUs, one thread per core,
  15 GiB of memory, Linux.
- Python 3.13, PyTorch 2.15.0 and torchvision 0.29.2 (the PyPI build, run on
  the CPU), ONNX Runtime 1.24.1 with OpenVINO 2026.5 (`onnxruntime-openvino`),
  onnx 1.23.2.
- Measured on 2026-12-05 with `scripts/cpu-throughput.py`: random weights
  (speed does not depend on them), eval mode, `torch.inference_mode()`,
  channels-last memory; bf16 is `torch.autocast("cpu", torch.bfloat16)`.
  Each figure is the best of five 2-second rounds after three warm-up runs.
  The ONNX rows use `pogoro.export.to_onnx` and `pogoro.export.onnx_session`.

## One thread (per core)

| model | runtime | precision | batch | images/s per core |
|---|---|---|---|---|
| ResNet-18 | PyTorch | fp32 | 1 | 38.4 |
| ResNet-18 | PyTorch | bf16 | 1 | 83.2 |
| ResNet-18 | ONNX Runtime, OpenVINO | fp32 | 1 | 50.7 |
| ResNet-18 | ONNX Runtime, CPU | fp32 | 1 | 51.2 |
| ResNet-18 | PyTorch | fp32 | 8 | 47.5 |
| ResNet-18 | PyTorch | bf16 | 8 | 169.7 |
| ResNet-18 | ONNX Runtime, OpenVINO | fp32 | 8 | 51.1 |
| ResNet-18 | ONNX Runtime, CPU | fp32 | 8 | 49.8 |
| ResNet-50 | PyTorch | fp32 | 1 | 15.2 |
| ResNet-50 | PyTorch | bf16 | 1 | 22.8 |
| ResNet-50 | ONNX Runtime, OpenVINO | fp32 | 1 | 19.0 |
| ResNet-50 | ONNX Runtime, CPU | fp32 | 1 | 18.6 |
| ResNet-50 | PyTorch | fp32 | 8 | 15.9 |
| ResNet-50 | PyTorch | bf16 | 8 | 51.7 |
| ResNet-50 | ONNX Runtime, OpenVINO | fp32 | 8 | 22.4 |
| ResNet-50 | ONNX Runtime, CPU | fp32 | 8 | 21.4 |

A first run of the same script, before OpenVINO was installed, agreed within
about 10% (ResNet-18 fp32 batch 1: 36.5 PyTorch, 52.7 ONNX Runtime 1.32;
ResNet-50 bf16 batch 8: 52.6).

## All four threads

Measured after the machine's other work had settled (load average 1.4 at the
start; other work came and went during the run, so these are on the low side).

| model | runtime | precision | batch | images/s (4 threads) | per core |
|---|---|---|---|---|---|
| ResNet-18 | PyTorch | fp32 | 1 | 107.1 | 26.8 |
| ResNet-18 | PyTorch | bf16 | 1 | 155.1 | 38.8 |
| ResNet-18 | ONNX Runtime, OpenVINO | fp32 | 1 | 182.0 | 45.5 |
| ResNet-18 | ONNX Runtime, CPU | fp32 | 1 | 175.7 | 43.9 |
| ResNet-18 | PyTorch | fp32 | 8 | 144.6 | 36.1 |
| ResNet-18 | PyTorch | bf16 | 8 | 287.4 | 71.8 |
| ResNet-18 | ONNX Runtime, OpenVINO | fp32 | 8 | 194.3 | 48.6 |
| ResNet-18 | ONNX Runtime, CPU | fp32 | 8 | 183.9 | 46.0 |
| ResNet-50 | PyTorch | fp32 | 1 | 34.4 | 8.6 |
| ResNet-50 | PyTorch | bf16 | 1 | 58.8 | 14.7 |
| ResNet-50 | ONNX Runtime, OpenVINO | fp32 | 1 | 70.8 | 17.7 |
| ResNet-50 | ONNX Runtime, CPU | fp32 | 1 | 71.7 | 17.9 |
| ResNet-50 | PyTorch | fp32 | 8 | 57.8 | 14.4 |
| ResNet-50 | PyTorch | bf16 | 8 | 133.2 | 33.3 |
| ResNet-50 | ONNX Runtime, OpenVINO | fp32 | 8 | 81.4 | 20.3 |
| ResNet-50 | ONNX Runtime, CPU | fp32 | 8 | 84.9 | 21.2 |

Four threads do not give four times one thread: PyTorch keeps 55% to 90% of
the one-thread rate per core in fp32 and 40% to 65% in bf16; ONNX Runtime
keeps 85% to 100%. A first attempt while the machine was busy with other work
gave PyTorch figures up to 25 times lower: PyTorch's threads slow down badly
when they share cores. Size a job's threads to its CPUs (`pogoro.accel` does)
and keep other work off them.

## What the numbers say

- **bf16 is the big win on CPUs that have AMX** (or AVX512-BF16): at batch 8,
  3.3x to 3.6x faster than fp32 on one thread and 2.0x to 2.3x on four. At
  batch 1 the gain is smaller (1.5x to 2.2x on one thread). On a CPU without those instructions bf16 is slower than fp32;
  `pogoro.accel` turns it on only where it helps.
- **Batch frames.** Batch 8 is 2.0x to 2.3x faster per frame than batch 1 with
  bf16, and 1.05x to 1.25x with fp32.
- **ONNX Runtime helps fp32**: 1.1x to 1.4x faster than PyTorch fp32 on one
  thread and 1.3x to 2.1x on four, with OpenVINO and ONNX Runtime's own CPU
  code within 6% of each other. At batch 8 it does not beat PyTorch bf16 on
  an AMX CPU; at batch 1 on four threads it does.
- **Estimate a job** as frames / (per-core rate x cores), then add start-up
  (image pull, package install, model load) and video decoding, which these
  numbers leave out: `examples/video_batch.py` doubles the compute time and
  adds three minutes. A 4-CPU job running ResNet-50 in fp32 at batch 8 does
  about 58 frames a second, so 18,000 frames (10 minutes of 30 fps video) take
  about 5 minutes of compute.
- Hosts differ. Treat these as the speed of a recent server CPU; an older or
  busier one is slower.
