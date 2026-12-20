"""Run GPU code on any machine: a Pogoro GPU when one fits, CPUs when not.

The function below is ordinary CUDA PyTorch. `gpu_enabled=True` sends it to a
GPU host when Pogoro can give this account one; otherwise it runs on CPU hosts
through the CUDA fallback, so `.cuda()` and `device="cuda"` still work.
`.run_many` splits the work into chunks that run side by side, which is how a long
CPU run stays fast and cheap: ten 4-CPU jobs for six minutes cost the same as
one for an hour and finish ten times sooner.

The same pattern fits pose estimation over video, transcription, embeddings
and image batches: one call per chunk of input.

    python examples/gpu_anywhere.py http://127.0.0.1:PORT   (a local test server)

On your own machine, `import pogoro.accel; pogoro.accel.enable()` makes the
same function run on its CPU or Apple GPU with no job at all:
`score_chunk.local(0, 8)`.
"""
import sys

import pogoro
from pogoro.remote import configure

if len(sys.argv) != 2:
    raise SystemExit("usage: gpu_anywhere.py http://127.0.0.1:PORT")
# Against Pogoro itself: configure(pogoro.Client()) reads PGR_API_KEY.
configure(pogoro.Client(sys.argv[1], "pgr_docs_test_only_key"))


@pogoro.function(gpu_enabled=True, timeout=1800)
def score_chunk(seed, n):
    import torch
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3), torch.nn.ReLU(),
                                torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                torch.nn.Linear(16, 4)).cuda().eval()
    frames = torch.randn(n, 3, 128, 128, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        out = model(frames)
    return {"seed": seed, "device": torch.cuda.get_device_name(), "mean": float(out.float().mean())}


# Two chunks side by side; a real run would use many, a few at a time.
print(score_chunk.run_many([(0, 256), (1, 256)], parallel=2))
