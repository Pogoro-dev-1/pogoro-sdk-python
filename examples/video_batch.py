"""Predict over a folder of videos with a trained PyTorch model: one job per
video (or per frame range of a long one), several at a time, with a budget.

    python examples/video_batch.py URL MODEL VIDEO_DIR [--model-kind resnet50]
        [--parallel 8] [--budget 5] [--chunk-frames 18000] [--image IMAGE]

    python examples/video_batch.py http://127.0.0.1:PORT   (a local test server: a demo plan)

MODEL is a saved model that takes a batch of 224x224 RGB frames, normalized as
for ImageNet, and returns one row of scores per frame: a `.pt2` file from
`torch.export.save` (export it with a dynamic batch dimension), or a
TorchScript `.pt` file from `torch.jit.save`. Each job writes one JSON line per frame
({"frame", "top", "score"}) to an output named predictions-<job id>, which this
script downloads next to the video as VIDEO.predictions.jsonl.

The jobs run with `gpu_enabled=True`: on a GPU when Pogoro can give the job
one, else on 4 CPUs, where the same CUDA code still runs. Decoding needs
OpenCV in the job; with the default image it is installed when the job starts,
and a job that installs packages runs on CPUs. For GPU runs pass `--image`, an
image of yours with torch and opencv-python-headless.

Before anything is sent, the script estimates each job's time and price on
CPUs from the measured throughput in docs/cpu-throughput.md and stops if the
total is over the budget. `max_cost_usd` also stops the run once the jobs that
finished cost more. Counting frames needs OpenCV here too; without it each
video is guessed at --guess-frames frames.

For one very long video, code that uses `pogoro.my_share` over frame ranges
inside the job lets Pogoro split it over several machines when no single one
can run it; that is Pogoro's choice, not the caller's.
"""
import argparse
import hashlib
import pathlib

import pogoro
from pogoro.auto import estimate
from pogoro.uploads import job_input

# Frames per second per CPU core at batch 8, PyTorch on 4 threads, from
# docs/cpu-throughput.md (a CPU with AMX; bf16 needs AMX or AVX512-BF16 to be
# this fast). Video decoding and resizing are not included; SAFETY covers them
# and slower CPUs.
FRAMES_PER_SECOND_PER_CORE = {
    "resnet18": {"bf16": 71.0, "fp32": 36.0},
    "resnet50": {"bf16": 33.0, "fp32": 14.0},
}
SAFETY = 2.0
JOB_CPU, JOB_RAM_MB = 4, 8192       # the size of a GPU-mode job on CPUs
START_SECONDS = 180                  # image pull, package install, model load
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

# Runs in the job. Plain CUDA code: on CPUs the CUDA calls run on the CPU, and
# float16 autocast becomes bfloat16 where the CPU supports it.
JOB_CODE = r'''
import json, os, sys
import cv2, numpy as np, torch
start, end = int(sys.argv[1]), int(sys.argv[2])
device = "cuda" if torch.cuda.is_available() else "cpu"
path = sys.argv[3]
if path.endswith(".pt2"):
    model = torch.export.load(path).module().to(device)
else:
    model = torch.jit.load(path, map_location=device).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
cap = cv2.VideoCapture("/work/in/video")
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
os.makedirs("/work/out", exist_ok=True)
out = open("/work/out/predictions.jsonl", "w")
frame_no, batch, numbers = start, [], []
def flush():
    x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float().div(255)
    x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        score, top = model(x).float().softmax(1).max(1)
    for n, t, s in zip(numbers, top.tolist(), score.tolist()):
        out.write(json.dumps({"frame": n, "top": t, "score": round(s, 4)}) + "\n")
    batch.clear(); numbers.clear()
while frame_no < end:
    ok, frame = cap.read()
    if not ok:
        break
    batch.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (224, 224)))
    numbers.append(frame_no)
    frame_no += 1
    if len(batch) == 8:
        flush()
if batch:
    flush()
out.close()
print(f"frames {start}-{frame_no} on {device}")
'''


def count_frames(path, guess):
    try:
        import cv2
    except ImportError:
        return guess
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return n or guess


def plan_jobs(videos, chunk):
    """(video, name, start, end) per job: each video cut into ranges of at most `chunk` frames."""
    jobs = []
    for video, name, frames in videos:
        for start in range(0, max(frames, 1), chunk):
            jobs.append((video, name, start, min(frames, start + chunk)))
    return jobs


def job_seconds(frames, kind, precision):
    rate = FRAMES_PER_SECOND_PER_CORE[kind][precision] * JOB_CPU
    return START_SECONDS + int(SAFETY * frames / rate)


def upload_once(client, project, prefix, data, path):
    """The job input for `data` at `path`, uploaded unless it already is. Its
    size and sha256 let the host check the bytes it receives."""
    name = f"{prefix}-{hashlib.sha256(data).hexdigest()[:20]}"
    if client.find_artifact(project, name) is None:
        client.upload_artifact(project, name, data)
    return job_input(name, path, data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("url")
    ap.add_argument("model", nargs="?")
    ap.add_argument("videos", nargs="?")
    ap.add_argument("--model-kind", choices=sorted(FRAMES_PER_SECOND_PER_CORE), default="resnet50",
                    help="the model whose measured speed is closest to yours, for the estimate")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="fp32",
                    help="bf16 only if the hosts' CPUs have it; fp32 is the safe estimate")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--budget", type=float, default=5.0, help="most US dollars to spend in all")
    ap.add_argument("--chunk-frames", type=int, default=18000, help="most frames per job")
    ap.add_argument("--guess-frames", type=int, default=9000)
    ap.add_argument("--image", help="your image with torch and opencv-python-headless")
    a = ap.parse_args()

    # Against Pogoro itself: pogoro.Client() reads PGR_API_KEY.
    client = pogoro.Client(a.url, "pgr_docs_test_only_key")
    if a.model and a.videos:
        files = sorted(p for p in pathlib.Path(a.videos).iterdir() if p.suffix.lower() in VIDEO_TYPES)
        videos = [(p, p.name, count_frames(p, a.guess_frames)) for p in files]
        model_bytes = pathlib.Path(a.model).read_bytes()
    else:
        videos = [(None, "demo.mp4", 27000)]  # a 15-minute video at 30 frames a second
        model_bytes = b"demo"
    jobs = plan_jobs(videos, a.chunk_frames)

    info = client.job_size()
    total = 0
    for _, _, start, end in jobs:
        price = estimate(info, cpu=JOB_CPU, ram_mb=JOB_RAM_MB, timeout_s=job_seconds(end - start, a.model_kind,
                                                                                     a.precision))
        total += price.max_micros
    frames = sum(end - start for _, _, start, end in jobs)
    print(f"{len(jobs)} jobs, {frames} frames, at most {pogoro.format_usd(total)} on CPUs")
    if total > a.budget * 1_000_000:
        raise SystemExit(f"over the budget of ${a.budget:.2f}: raise --budget or use fewer videos")

    project = client.default_project_id()
    model_path = "/work/in/model.pt2" if a.model and a.model.endswith(".pt2") else "/work/in/model.pt"
    model_input = upload_once(client, project, "model", model_bytes, model_path)
    items = []
    for video, name, start, end in jobs:
        video_input = upload_once(client, project, "video", video.read_bytes() if video else b"demo",
                                  "/work/in/video")
        timeout = 2 * job_seconds(end - start, a.model_kind, "fp32")
        items.append({"command": ["python", "-c", JOB_CODE, str(start), str(end), model_path],
                      "project_id": project, "timeout_s": timeout,
                      "inputs": [model_input, video_input],
                      "outputs": [{"path": "/work/out/predictions.jsonl", "artifact": "predictions-{{job_id}}"}]})
    setup = {"image": a.image} if a.image else {"runtime": "pytorch-cpu", "packages": ["opencv-python-headless"]}
    results = client.run_many(items, parallel=a.parallel, gpu_enabled=True, max_cost_usd=a.budget,
                              keep_going=True, timeout=max(i["timeout_s"] for i in items) + 600, **setup)

    by_video = {}
    for (video, name, start, end), r in zip(jobs, results):
        if isinstance(r, Exception):
            print(f"{name} [{start}, {end}): error {r}")
            continue
        print(f"{name} [{start}, {end}): {r.job.status}")
        art = client.find_artifact(project, f"predictions-{r.job.id}") if video and r.ok else None
        if art:
            by_video.setdefault(video, []).append((start, client.download_artifact(art)))
    for video, parts in by_video.items():
        target = video.with_name(video.name + ".predictions.jsonl")
        target.write_bytes(b"".join(data for _, data in sorted(parts, key=lambda p: p[0])))
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
