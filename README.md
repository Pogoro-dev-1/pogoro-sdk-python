# pogoro

The Python SDK for Pogoro. Run a command or a Python function on a remote
CPU or GPU with one call: no image to pick, no container to build, no polling
loop to write.

```
pip install pogoro            # no dependencies
pip install 'pogoro[remote]'  # adds cloudpickle, for closures and any argument type
pip install 'pogoro[joblib]'  # adds joblib and cloudpickle, for the joblib backend
pip install 'pogoro[relay]'   # adds cryptography, for relayed transfer of job inputs
```

Python 3.9 or newer. The core package uses only the standard library;
joblib, tqdm, IPython, cloudpickle and cryptography are used when installed
and never required.

## Sign in

Create an API key on your account page (`https://pogoro.net/account`) and set it:

```
export PGR_API_KEY=<your API key>
```

`pogoro.Client()` with no arguments then works. It looks, in order, at:

- **Server:** the `base_url` you pass, `PGR_SERVER`, the server of your CLI
  sign-in, then `https://pogoro.net`.
- **Key:** the `token` you pass, `PGR_API_KEY`, `PGR_TOKEN`, then the key the
  CLI saved at sign-in, but only for the server that sign-in belongs to, so a
  key is never sent to a different server.

The client refuses plain `http://` to anything but
your own machine, because the key goes with every request
(`allow_insecure=True` turns that off for a test server). API requests never
follow redirects: a 3xx raises `PogoroError` with code `redirect_refused`, so
the key only ever goes to the server you named. `client.whoami()` checks that
a key works.

**Never ship a client to a job.** A `Client` cannot be pickled: putting one in
a closure or an argument of a remote function raises `TypeError` instead of
handing your API key to the host that runs the job. Inside a job, make one
with `pogoro.Client()` (with a key from a project secret).

## Run a command

```python
import pogoro

r = pogoro.invoke("python -c 'print(6 * 7)'")
print(r.output)       # 42
print(r.exit_code)    # 0
print(r.cost_usd)     # what the run cost, in US dollars
r.raise_for_status()  # raises pogoro.JobFailed unless it succeeded
```

`invoke` submits the job, streams its logs, waits for it and returns a
`Result`. `run` submits and returns the `Job` at once. A string runs with
`sh -c`; a list runs as it is. Both take the job's other settings as keyword
arguments (`cpu`, `ram_mb`, `env`, `timeout_s`, `secrets`, `job_class`, ...).

```python
client = pogoro.Client()
job = client.run(["python", "train.py"], runtime="pytorch", env={"EPOCHS": "3"})
for chunk in client.logs(job.id):
    print(chunk.text, end="")
print(client.wait(job.id).status)
```

## Runtimes

Pick a runtime instead of an image. Every runtime is a pinned public image.

| runtime       | image                                            | notes |
|---------------|--------------------------------------------------|-------|
| `python`      | `python:3.13-slim`                               | the default |
| `python-3.12` | `python:3.12-slim`                               | |
| `python-3.13` | `python:3.13-slim`                               | |
| `datascience` | `python:3.13-slim`                               | installs NumPy, pandas, SciPy, scikit-learn, Matplotlib at start |
| `node`        | `node:22-slim`                                   | |
| `ubuntu`      | `ubuntu:24.04`                                   | |
| `cuda`        | `nvidia/cuda:12.6.3-runtime-ubuntu24.04`         | GPU (`gpu.s`) |
| `pytorch`     | `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime` | GPU (`gpu.s`); torch and NumPy included |
| `pytorch-cpu` | `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime` | the same image on CPUs; used when GPU code runs on CPUs |

```python
pogoro.invoke("nvidia-smi", gpu=True)              # cuda or pytorch runtime, gpu.s
pogoro.invoke("python train.py", gpu="m")          # pytorch runtime, gpu.m
pogoro.invoke("python fit.py", packages=["numpy", "scipy>=1.13"])
pogoro.invoke("node app.js", runtime="node", packages=["lodash@4"])
pogoro.invoke("my-tool --x", image="ghcr.io/me/tool:1.2")   # your own image
```

- **Packages** are installed from PyPI (or npm) when the job starts. The job
  then gets network access to that registry's hosts only, plus any
  `egress_allow` hosts you list. Each entry is one package with an optional
  version; anything starting with `-` is refused, so an entry cannot change
  where packages come from. With your own image, pass `installer="pip"` or
  `"npm"`.
- **GPU jobs** run with no network at all, so `run` installs their packages
  first, in a short setup job on CPUs that the GPU job waits for
  (`job.setup_job`); the next GPU job with the same packages and image skips
  it. Packages for a GPU job may take up to 512 MiB packed; past that, build
  an image with them. The `pytorch` runtime already has torch and NumPy.
- `gpu=True` means `gpu.s`; `gpu="m"` and `gpu="l"` ask for bigger GPUs. A GPU
  job takes its size from its class, so `cpu` and `ram_mb` are refused with it.
- The coordinator checks every image for known critical vulnerabilities and
  refuses one that fails; the error says why.

`pogoro.runtime_ids()` lists them and `pogoro.RUNTIMES` has the details.
`client.prepare(...)` shows what `run` would send without sending it.

## Auto size

Let Pogoro pick the runtime, CPUs, memory and, for CUDA code, a GPU from the
job itself. The pick and its price are shown before anything is sent, for
example:

```python
r = pogoro.invoke("python train.py", resources="auto",
                  sources={"train.py": open("train.py").read()})
```

```
pogoro auto: 2 CPUs, 4 GiB memory, python:3.13-slim; about $0.0600/hour, up to $0.0600 if it runs the full 1 hour
  uses NumPy, pandas or similar: 2 CPUs, 4 GiB
```

- Auto reads the command, `packages`, `sources` (`{path: source}`, which it
  only scans) and `data_bytes` (input the job reads, to size memory). Nothing
  but the public price list is fetched; nothing is uploaded.
- It fills only what you left unset: `runtime`, `image`, `gpu`, `job_class`,
  `cpu` or `ram_mb` you pass are kept. A `cpu` or `ram_mb` you pass means the
  job stays on CPUs.
- Rules: 1 CPU and 2 GiB by default; NumPy, pandas, SciPy, scikit-learn and
  similar get 2 CPUs and 4 GiB (and the `datascience` runtime when you list no
  packages); PyTorch, TensorFlow, JAX on the CPU get 4 CPUs and 8 GiB (PyTorch
  uses the `pytorch` image); parallel code gets at least 4 CPUs; memory is at
  least twice `data_bytes` plus 1 GiB. All capped at the coordinator's limits.
- A GPU is picked only when the code uses CUDA (`.cuda(`, `torch.cuda`, a
  `"cuda"` device, `nvidia-smi`, CuPy), the coordinator publishes GPU prices,
  and the job installs nothing (GPU jobs have no network). Otherwise it stays
  on CPUs and says why.
- **The price comes first.** Before anything is sent, `on_estimate(plan)` gets
  the pick and `plan.estimate` (`max_micros` for the whole time limit,
  `hourly_micros`). By default it prints as above to stderr. Return `False`
  to send nothing (`PogoroError` with code `estimate_declined`). The estimate
  is the base price; the job's own `estimated_cost_micros` after submit is the
  coordinator's maximum, with any host price multiplier included.
- `client.plan(command, ...)` returns the same `AutoPlan` without sending;
  `plan.submit["body"]` is exactly what would be sent.
- `@pogoro.function(resources="auto")` reads the function's own source.

## GPU code anywhere

Turn on GPU mode and code written for an NVIDIA GPU runs on Pogoro whether or
not a GPU is free, and on a laptop that has none.

```python
client = pogoro.Client(gpu_enabled=True)       # every job from this client
# or: export PGR_GPU_ENABLED=1                 # every client in this process

pogoro.invoke("python train.py", gpu_enabled=True)   # one job
@pogoro.function(gpu_enabled=True)
def embed(texts): ...
```

| Setting | What the job gets |
| --- | --- |
| `gpu_enabled=True` | A GPU when Pogoro can give one; otherwise CPUs, with the GPU code still working. `job.fallback` says why it went to CPUs. |
| `emulate_gpu=True` | Always CPUs, with the GPU code working. For tests and CI. |
| `gpu=True` (or `"m"`, `"l"`) | A real GPU only; refused when there is none. |
| none of these (default) | A plain CPU job, as before. |

- On CPUs, `.cuda()`, `.to("cuda")`, `device="cuda"`, GPU checkpoints, CUDA
  autocast and `torch.cuda` calls all work. The job uses the `pytorch-cpu`
  runtime unless you name one, and gets 4 CPUs and 8 GiB unless you size it.
  Unlike a GPU job, it can install `packages`.
- A GPU is tried only when Pogoro publishes GPU prices and you did not size
  the job (`cpu`, `ram_mb`). A refused GPU submit started nothing, so nothing
  runs twice. With `resources="auto"`, CUDA code that gets no GPU goes to CPUs
  the same way.
- On CPUs with AMX or AVX512-BF16, CUDA float16 autocast becomes bfloat16;
  elsewhere it runs at full precision. Math libraries use exactly the job's
  CPUs, so a job neither wastes nor oversubscribes them.
- Other CUDA libraries work on CPUs too where they can; see the next section.
  A CPU is slower than a GPU: split long work with `run_many` (below).

**On your own machine.** `import pogoro.accel; pogoro.accel.enable()` before
or after `import torch` makes the same code run on a Mac (Apple GPU), an Intel
GPU, or the CPU, with no job at all. On a machine with a CUDA GPU it changes
nothing. `pogoro.accel.status()` says what it picked.

## Libraries that need CUDA

`run` looks at the command, `packages` and `sources` (`{path: source}`, the
files your job runs; optional) for libraries built for NVIDIA GPUs, and makes
the job fit them:

- **On a GPU** (`gpu=True`, or `gpu_enabled=True` when a GPU is free), the
  CUDA 12 build of each library is installed for you: `packages=["cupy"]`
  installs `cupy-cuda12x`, `onnxruntime` becomes `onnxruntime-gpu`, `jax`
  becomes `jax[cuda12]`, and a library your code imports but the runtime
  lacks (CuPy, DALI, xFormers, ...) is added. With your own image, only the
  `packages` you list are installed.
- **On CPUs** (`emulate_gpu=True`, or `gpu_enabled=True` with no GPU), these
  run without a GPU:

  | Library | On CPUs |
  | --- | --- |
  | PyTorch | the CPU (see above) |
  | CuPy, `cupyx.scipy` | NumPy and SciPy (custom kernels need a GPU) |
  | Numba `@cuda.jit` | Numba's CUDA simulator |
  | Triton kernels | Triton's interpreter |
  | ONNX Runtime | the CPU provider |
  | NVIDIA DALI | its CPU operators; the GPU video reader becomes a CPU reader (needs `av` or `opencv-python-headless`) |
  | xFormers, FlashAttention | PyTorch's `scaled_dot_product_attention` |
  | TensorFlow, JAX, bitsandbytes, spconv, Warp, MMCV ops | the CPU |
  | Faiss GPU indexes | CPU indexes |
  | `nvidia-smi`, NVML (`pynvml`) | describe the emulated device |

- **Needs a real GPU:** PyCUDA, CUDA Python, TensorRT and Torch-TensorRT,
  vLLM, DeepSpeed, Apex, Transformer Engine, Mamba kernels, Unsloth, RAPIDS
  (cuDF, cuML, cuGraph, cuCIM), tiny-cuda-nn, OpenCV's CUDA module, and your
  own CUDA code (`.cu` files, `CUDAExtension`, `nvcc`). A job that would run
  them on CPUs is refused before it is sent (`PogoroError` with code
  `gpu_required`), and with `gpu_enabled=True` a refused GPU raises the same
  error instead of falling back. Run such a job with `gpu=True`.

A GPU job with packages waits for a setup job that installs them and stores
them as `pgr-pkgs-...` artifacts in your project; later GPU jobs with the same
packages reuse those artifacts instead of installing again, and GPU jobs of one
client that need the same packages share one lookup. A setup job's
idempotency key comes from its package set (`pgr-setup:<sha256>`), so every
call, retry and redelivery with the same packages, from any client, gets the
same setup job back within the idempotency window. If it failed or was
cancelled, or succeeded but its packages are gone, the next is sent as
`pgr-setup:<sha256>:2`, then `:3`; after that the call raises `PogoroError`
with code `setup_failed`, naming the last one.
**The SDK never cancels a setup job**: a GPU submit that is refused after its
setup job was sent leaves that setup job running (it may bill for up to about
an hour of 2-CPU time), and its output, the package cache, is reused by the
next call. **These artifacts are written by the host that
ran the setup job**, and Pogoro cannot check that host's work: a dishonest
setup host could plant code that later GPU jobs with those packages run. See
[SECURITY.md](https://github.com/Pogoro-dev-1/pogoro-sdk-python/blob/main/SECURITY.md).

`pogoro.cuda_libs.detect(command, files, packages)` shows what was found, and
`pogoro.cuda_libs.table()` lists every library.

## Parallel jobs

```python
results = client.run_many([f"python score.py --part {i}" for i in range(20)],
                          parallel=10, max_cost_usd=5)
batches = embed.run_many([batch1, batch2, batch3], parallel=3)
```

- `parallel`: how many jobs run at the same time (default 4).
- `max_cost_usd`: the most all of them may cost together. Past it nothing
  more starts and the running jobs are cancelled.
- `keep_going=True`: an error takes that item's place in the results instead
  of stopping the rest. Without it, an item's error (a refused submit, a 404)
  stops new submits and is raised once the running jobs finish; only a
  timeout, the budget or an interrupt cancels the running jobs.
- `on_done(index, result)`: called as each job ends.

Results come back in the order given. Each item is a command, or a dict with
`"command"` and settings for that item only. If the API key is at its limit of
jobs at once, `run_many` waits for one to finish (until that item's
`timeout`) instead of failing. A passing
failure of one item (a dropped connection, a timeout, 429, 5xx) is ridden out
for that item, under its key, and never cancels the batch.

- `ordered=False`: results in the order the jobs finish instead.
  `result.index` is each one's place in the list you gave.
- `progress=True`: shows how many have finished, how many failed and the cost
  so far, as a tqdm bar when tqdm is installed, else one line on stderr. It is
  on by default in Jupyter only; `progress=False` turns it off there.

**Results as they finish.** `run_each` takes the same arguments and yields each
`Result` as soon as its job ends, like `asyncio.as_completed`:

```python
for r in client.run_each(commands, parallel=10):
    print(r.index, r.ok, r.output)

async for r in pogoro.aio.AsyncClient().run_each(commands, parallel=10):
    ...
```

The jobs start when the loop starts. Leaving the loop early (`break`, an
error, closing the generator, cancelling the task) cancels the jobs still
running and starts no more.

`examples/video_batch.py` is a full recipe: a trained model over a folder of
videos, one job per video (or frame range), with a price estimate from
[docs/cpu-throughput.md](https://github.com/Pogoro-dev-1/pogoro-sdk-python/blob/main/docs/cpu-throughput.md) checked against a budget
before anything is sent.

## Same packages as on your machine

`packages="auto"` installs in the job the packages your code imports, at the
versions installed on your machine, so a job does not fail for a missing or
different package:

```python
pogoro.invoke("python fit.py", packages="auto", sources={"fit.py": open("fit.py").read()})

@pogoro.function(packages="auto")
def fit(data):
    import sklearn
    ...
```

- What it reads: for a command, the command and `sources`; for a function, its
  source and, when it is shipped with cloudpickle, every module the call
  refers to (its arguments included).
- Each package is pinned (`numpy==2.1.3`). Left out: the standard library,
  packages the runtime already has (torch and NumPy on `pytorch`), your own
  modules, and this SDK. A package installed from a local folder or from
  version control cannot be installed from PyPI; it is left out with a warning.
- A file instead: `packages="requirements.txt"` (any `requirements*.txt`, with
  `-r` includes), `"pyproject.toml"` (its `[project] dependencies`) or
  `"pylock.toml"` or `"uv.lock"`. Environment markers are applied for a Linux
  job on your Python version. From `uv.lock` the job gets your project's
  dependencies at the locked versions, not its dependency groups (such as
  `dev`); for optional dependencies, pass
  `pogoro.packages.from_file("uv.lock", extras=["gpu"])` as `packages=`.
  Your own project, and packages locked from a folder or version control, are
  left out with a warning. Reading TOML needs Python 3.11, or the `tomli`
  package.
- `pogoro.packages.for_code(command, sources)` and
  `pogoro.packages.from_file(path)` show the list without running anything.

With cloudpickle, functions from your own modules (files next to your script,
or a package installed from a local folder) are shipped with the call, since
the job could not import them.

## Split jobs

Pogoro can run one job as several parts on separate machines at once. You do
not choose this: Pogoro decides, and only as a last resort, because a split
costs more (every part fetches the environment and the inputs again, and one
lost part restarts them all). A job runs whole on one machine whenever one can
take it, and is split only when no machine could hold it whole, or when the
one that could has not freed up after a while.

Only a CPU job (no `job_class`, no GPU) whose program reads its part can be
split. `run` notices that by itself when the command or `sources` name
`PGR_PART_INDEX` or `PGR_PART_COUNT`, and Pogoro picks the number and size of
the parts:

```python
job = client.run("python score.py", cpu=32, ram_mb=131072,
                 sources={"score.py": open("score.py").read()})  # it calls pogoro.part()
```

The old `parts=`, `min_part_ram_mb=`, `max_parts=` and `splittable=` options
are ignored with a `DeprecationWarning`.

Every part runs the same command with the same inputs and cannot reach the
other parts, so each one picks its own share of the work:

```python
import pogoro

index, count = pogoro.part()                      # (0, 1) when not split
for path in pogoro.my_share(sorted(all_files)):   # this part's consecutive slice
    ...
```

`pogoro.part()` reads `PGR_PART_INDEX` (from 0) and `PGR_PART_COUNT`; a job
that does not install this package can read them itself, with defaults 0 and 1.

- **Outputs.** Each part's output files are saved separately, as
  `part-<index>/<name>` for an output named `<name>`, so parts never overwrite
  each other. Join them yourself after the job (in index order, if order matters).
- **Logs.** `client.logs(job.id)` gives every part's lines merged, each
  prefixed `[part N] `; `client.logs(job.id, part=N)` gives one part's.
- **Status.** The job succeeds when every part succeeds. If one part fails,
  the job fails and the other parts are stopped. If a part's machine is lost,
  the whole job is queued again and every part starts over. `job.parts` lists
  each part's status, size and exit code once the job is planned.
- **Cost.** The job costs what its parts cost together.

## Retry-safe submits

Every submit carries an idempotency key (the `Idempotency-Key` header, a random
32-character key per submit), and the client sends the same key on each retry
of that submit. So a submit whose answer was lost (a dropped connection, a
500, 502, 503 or 504) is retried safely: Pogoro answers a repeated key with the
job it already made instead of starting a second one.

Pass your own key to dedupe across your own retries, such as a web app that
may handle the same queue message twice:

```python
job = client.run("python render.py", idempotency_key=message.id)   # 1-128 of A-Z a-z 0-9 _ . : -
job.replayed    # True when this key had already made this job
```

- Keys are kept for 24 hours, per account. The same key with a different job
  raises `pogoro.IdempotencyKeyReused`, and that job is not submitted (except
  a key that only a 0.5.0 CPU fallback used; see below). For a
  keyed GPU job with packages, finding out may first send a setup job of
  those packages (see below): at most one per try, and never more than the
  three setup keys of a package set per idempotency window.
- A key may not start with `pgr-setup:` or end in `:cpu` (`ValueError`): those
  are reserved for keys the SDK makes.
- A refused submit (a 4xx) is not kept, so its key can be used again.
- When a GPU submit is refused and the job goes to CPUs, the CPU job is sent
  with the same key (the refused submit stored nothing). When a GPU submit is
  answered `IdempotencyKeyReused`, the CPU body is sent with that key once, so
  the retry of a call that fell back earlier gets its CPU job back (before any
  setup job lookup below). A call that fell back on 0.5.0 stored its CPU job
  under `key:cpu`; the coordinator answers `key` with that job, so its retry
  gets it back too (`job.fallback` says it ran on CPUs). The coordinator
  answers every submit with `key` that way while `key` has no record of its
  own, whatever the body: until that `key:cpu` record expires (24 hours), a
  call with `key` for another job (another command, packages or options, a
  CPU job, a `submit` body) also gets that CPU job back, with `job.replayed`
  True, and no job of the caller's is submitted, but a GPU call with packages
  may first send its setup job. `job.fallback` is set only when the body was
  for a GPU. Use a new key for another job.
- A GPU job's setup job has its own key, from its package set. Retrying with
  your key after that setup job succeeded (say after a restart) builds a body
  that no longer waits for it; on `IdempotencyKeyReused` the SDK sends the body
  that waited for the setup job of those packages, so the retry gets its job
  back. The SDK finds that setup job by POSTing its key (`:1`, then `:2`,
  `:3`); when there was none (a key reused for a changed GPU body, or the
  first upgrade redelivery of a key from 0.5.0 or older), that POST makes
  one, which runs like any setup job, and the lookup stops: at most one per
  try. Any other error from that POST is raised. The other way round, a
  retry after the packages were deleted (its body now waits for a new setup
  job) is sent without the setup job, then waiting for each earlier setup
  job of those packages; those POSTs replay or are refused and make no job,
  though preparing the retry may have sent the next setup job. Only the
  request that was refused is sent again, so the SDK's resend never answers
  a later call with the key for another job with the earlier job. (The
  coordinator itself still does for a key that has no record of its own and
  a 0.5.0 CPU fallback under `key:cpu`, as above: it answers with that CPU
  job, whatever the body.) A retry whose packages or options changed is a
  different job and raises `IdempotencyKeyReused`; use a new key then.
- A retry whose setup job failed gets its job back, which does not run.
  Preparing the retry finds that setup job dead and moves to the next setup
  key of the packages (`:2`, then `:3`), which may send one more setup job
  before the job comes back. Once `:1`, `:2` and `:3` have all failed, the
  retry raises `PogoroError` with code `setup_failed` instead, and the job
  is not sent again. The job comes back as it was first stored, so `job.status`
  reads `waiting`; `wait` and `follow` read it again and show it
  `cancelled`, with `failure_reason` `dependency_failed` (the coordinator
  cancels a job whose setup job failed).
- A setup job that is `lost` or `preempted` is still used: the coordinator
  requeues it, so it is not counted as failed. A redelivery whose earlier
  submit came from an older client that treated a lost or preempted setup job
  as dead (and moved to `:2`) may raise `IdempotencyKeyReused` until that
  setup job ends (while it is lost, preempted, or requeued and not yet
  finished).
- In `run_many`, give each item its own key in its dict.
- `client.submit(body, idempotency_key=...)` sends a body from `prepare` or
  `plan` the same way.
- A coordinator that does not support keys ignores them; there a retried
  submit after a lost answer can start a second job.

## Faster CPU inference

A CPU job that only predicts is often faster from ONNX Runtime than from
PyTorch, and then needs neither torch nor a GPU image:

```python
from pogoro import export

export.to_onnx(model, torch.randn(1, 3, 224, 224), "model.onnx")  # needs torch and onnx (and onnxscript)
session = export.onnx_session("model.onnx")                        # needs onnxruntime
scores = session.run(None, {"input": frames})[0]                   # any batch size
```

`onnx_session` uses OpenVINO when `onnxruntime-openvino` is installed, else
ONNX Runtime's own CPU code, with one thread per CPU the job may use. Both
packages are optional; a missing one raises `export.ExportError` naming what to
install. Measured speeds, PyTorch fp32 and bfloat16 and ONNX Runtime, are in
[docs/cpu-throughput.md](https://github.com/Pogoro-dev-1/pogoro-sdk-python/blob/main/docs/cpu-throughput.md).

## API keys and their limits

Keys made on the account page can carry a monthly spend limit, a daily job
limit, a limit of jobs at once and an end date. A job refused by one of them
raises `pogoro.KeyLimitExceeded` (`.limit` names which); the client never
retries it. `client.key_usage()` shows the key's limits and what it has used.
With a person's sign-in or an admin key, `list_keys`, `create_key`,
`update_key` (0 removes a limit) and `delete_key` manage keys from code.
`create_key` gives the key `DEFAULT_KEY_SCOPES` (jobs, artifacts, secrets)
unless you name others, and its answer holds the secret once, in `token`.

## Costs

Every `Job` and `Result` has `cost_micros` (USD micros: 1,000,000 is $1) and
`cost_usd`: the coordinator's running cost, which stops when the job ends (a
job that never ran cost nothing). It is the figure `pgr run` and the desktop app
show; the bill can differ from it by at most one 30-second tick, and the
account's billing (`client.billing()`) is the record.

```python
r = pogoro.invoke("python long.py", max_cost_usd=0.50)   # cancels the job past 50 cents
print(pogoro.format_usd(r.cost_micros))
print(client.spend(limit=20)["total_usd"])  # the newest 20 jobs
print(client.billing())                     # plan, balance, this month (signed-in person only)
```

`max_cost_usd` is checked each time the job is read, so a fast-growing job can
pass it by one read's worth before it is cancelled; it raises
`pogoro.BudgetExceeded`.

## Timeouts, cancels and failures

- `invoke`, `follow` and `run_many` cancel the job when its wait times out
  (`WaitTimeout`), when you interrupt it (Ctrl-C, or cancelling the asyncio
  task), or when it passes `max_cost_usd`. Nothing else cancels it: a status
  read that fails for a passing reason (a dropped connection, a timeout, 429,
  5xx, an answer that is cut off or not a job) is tried again with backoff
  until the timeout (each read ends by it), and an error such as
  401, 403 or 404 is raised without cancelling. Cancelling a job that already
  finished is not an error.
- A failed job is returned, not raised: check `r.ok` or call
  `r.raise_for_status()`. `r.output` keeps the last 1 MiB of output
  (`max_output_bytes`), and `r.truncated` says when it was cut. It is always
  one contiguous piece; a single chunk larger than that keeps its own tail.
- A failed log read never fails or cancels the job; logs are best effort.
- Reads are retried on 429, 502, 503 and 504 and on connection errors and
  timeouts, with backoff that honors `Retry-After` seconds up to `retry_max`
  (an HTTP date, or a negative, infinite or unreadable value, is ignored). Submits are retried the
  same way (and on 500), with one idempotency key for all tries, so a retry
  never starts the job twice (see Retry-safe submits). A 429 for a key limit
  or quota is never retried, nor a TLS certificate that does not verify.
- An answer that is not JSON raises `PogoroError` (`invalid_response`), and
  one over 64 MiB `response_too_large`.
- `timeout` (default 30 s) is how long an API request waits. Uploads and
  downloads to storage have no total limit; they fail only after
  `transfer_timeout` seconds (default 60) without progress; a PUT, which
  reports no progress, gets at least 600 s, more for a large body. Storage URLs
  must be https (unless `allow_insecure=True`), never get your API key, and
  are never redirected (`redirect_refused`).
- Mistakes the client can see (an empty command, an unknown runtime, GPU with
  packages, ...) raise `ValueError` before anything is sent.

## Your files as job inputs

```python
from pogoro.uploads import job_input

project = client.default_project_id()
data = open("data.bin", "rb").read()
client.upload_artifact(project, "data-v1", data)   # upload_file(project, "data-v1", "data.bin") streams it
client.run("python fit.py /work/in/data.bin", project_id=project,
           inputs=[job_input("data-v1", "/work/in/data.bin", data)])
```

- `job_input(artifact, path, data)` (or `size=` and `sha256=`) adds the
  file's size and SHA-256 to the input, so the host checks the bytes it
  receives before your command starts; a difference fails the job with
  `failure_reason` `input_digest_mismatch` (not billed). They are left out
  for a path the coordinator would refuse them on (`.` or `..` segments,
  doubled or trailing slashes, backslashes, control characters, over 1000
  bytes, outside `/work`). Remote functions send them on their own.
- Large files go in parts: when the coordinator advertises a size above which
  uploads go in parts, `upload_artifact` and `upload_file` send 64 MiB parts,
  each checked by SHA-256, retry a failed part twice and abort the upload on
  any failure. `upload_file` holds one part in memory at a time.
- An allowlisted-egress job whose route out through Pogoro's gateway could not
  be set up fails with a `failure_reason` starting `egress_gateway_unavailable:`
  (not billed).

### Local files, through the store or a relay

```python
job = client.run("python fit.py /work/in/data.bin",
                 uploads={"data.bin": "/work/in/data.bin"})          # store: uploaded first
job = client.run("python fit.py /work/in/data.bin",
                 uploads={"data.bin": "/work/in/data.bin"}, transport="auto")
print(job.transfer, job.transfer_note)   # "relay", or "store" and why
```

`uploads` maps local files to job paths (or give `(local, job path)` pairs),
like `pgr run --upload LOCAL=PATH`. `submit(body, uploads=...)` takes it too.

- `transport="store"` (the default) uploads each file as an artifact named
  `upload-<name>-<first 16 hex of its SHA-256>` before the submit; a file
  uploaded before is not sent again.
- `transport="relay"` streams the files to the host that claims the job
  through a Pogoro relay instead. The stream is end to
  end encrypted (Noise KK with a key made for this job only, then
  AES-256-GCM), and neither side learns the other's IP address: the SDK
  dials only relays named on the coordinator-signed relay list, by name, over
  TLS 1.3 pinned to each relay's key. `run` returns once the inputs are
  delivered. A dropped link resumes from the last chunk the host
  acknowledged; after every relay failed three times, durable inputs come
  from the store copy. A file that changed after it was hashed raises
  `PogoroError` with code `input_digest_mismatch`.
- `transport="auto"` relays when it can and uses the store when the server
  has relayed transfer off, the relay list does not verify, no relay answers,
  `cryptography` is missing, or the job also takes stored artifacts or can run
  as parts. `"relay"` refuses in those cases instead.
- `inputs_mode="durable"` (the default with relay or auto) also uploads a store
  copy while the relay streams (`run` waits for both), which the host takes if
  the relay stalls or no host takes the inputs within 6 hours;
  `"direct"` sends the files only through the relay (fastest start; the job
  fails `inputs_unavailable` if they stop arriving).
- Delivery is bounded: 6 hours in all, and a relay stream is dropped after 60 s
  with nothing moving either way. Past 6 hours, durable inputs are left to the
  store copy and direct ones raise `PogoroError` with code `relay_timeout`.
  When delivery fails or you interrupt it, the job is cancelled at once, the
  store copy is stopped, and the error carries `details["job_id"]`.
- Only inputs travel this way: outputs come back through the store. The SDK
  uses the TLS path every relay serves, not QUIC.
- **Trust model.** The coordinator is trusted: it names the relays, signs the
  relay list and hands out the host's key (`peer_key`) for each job. The
  list's signature only adds trust when you pin its keys in
  `PGR_RELAY_TICKET_PUBLIC_KEYS`; otherwise it is checked with keys the
  coordinator itself names. The end-to-end encryption protects your files
  from relays and anything between you and the host, not from the
  coordinator, and the host that runs the job sees them, as with the store.

## Run a Python function remotely

```python
import pogoro

@pogoro.function(cpu=2)
def total(values):
    return sum(values)

@pogoro.function(packages=["numpy"])
def norm(v):
    import numpy as np
    return float(np.linalg.norm(v))

print(total([1, 2, 3]))         # runs as a job: 6
print(total.local([1, 2, 3]))   # runs here
print(norm([3, 4]))             # 5.0
```

- `pogoro.function` is `pogoro.remote.remote`. It takes `runtime`, `image`,
  `packages` and `gpu` like `invoke`, plus the job settings.
- `pogoro.remote.run(fn, *args)` runs an undecorated function;
  `await pogoro.aio.run(fn, *args)` and `await total.aio(...)` are the async forms.
- The job runs `python:X.Y-slim` for your interpreter's version unless you
  name a runtime or image. A different Python minor version fails fast with
  `python_version_mismatch`. The `pytorch` image has its own Python version.
- Results are **JSON by default**. `result="pickle", trust_hosts=True` returns
  any picklable value. **This is unsafe**: unpickling runs code, and the host
  that runs the job can return any pickle, so it gets code execution on your
  machine. Without `trust_hosts=True` the call is refused
  (`pickle_requires_trust_hosts`).
- Without extras the function is shipped as source, so it must be a top-level
  `def` that imports what it needs inside its body, with JSON arguments. With
  `pogoro[remote]`, closures and other arguments are shipped with cloudpickle,
  and the job installs the same cloudpickle version when it starts (GPU jobs
  need an image that has it).
- If the wait times out or is interrupted, the job is cancelled and its key
  secret deleted. A passing status-read failure is waited out; a 401, 403 or
  404 is raised without cancelling.
- A result larger than 1 GiB is refused (`result_too_large`) before it is
  read.
- Each call leaves two artifacts (its payload and its result) in the project.
  The API has no artifact delete or paging yet, and each call reads the
  project's artifact list once, so very many calls make that list long: use a
  separate project for bulk work.

**Your code and arguments run on third-party hosts.** Do not pass credentials as
arguments; store them as project secrets.

## Executor

`pogoro.Executor` is a `concurrent.futures.Executor` that runs each call as a
job, so code written for `ProcessPoolExecutor` runs on Pogoro unchanged:

```python
from concurrent.futures import as_completed

with pogoro.Executor(parallel=8, packages="auto", cpu=2) as ex:
    print(list(ex.map(score, paths)))
    futures = [ex.submit(fit, part) for part in parts]
    for f in as_completed(futures):
        print(f.job_id, f.result())
```

- `Executor(client=None, parallel=4, **options)`: `options` are
  `pogoro.function`'s (`cpu`, `packages`, `gpu_enabled`, `timeout` per call,
  ...). `max_workers=` is accepted for `parallel`. A function decorated with
  `@pogoro.function` keeps its own settings.
- Values come back as JSON, as with `pogoro.function`; for any other value pass
  `result="pickle", trust_hosts=True` (see the warning above).
- `future.cancel()` cancels the call's job, even once it runs.
  `shutdown(cancel_futures=True)`, and leaving a `with` block on an error
  (Ctrl-C included), cancel every call not yet finished, running ones too.

## joblib and scikit-learn

`pogoro.joblib` adds a joblib backend named `"pogoro"` that runs each batch of
tasks as a job:

```python
import joblib, pogoro.joblib

pogoro.joblib.register(trust_hosts=True)
with joblib.parallel_config(backend="pogoro", n_jobs=8):
    squares = joblib.Parallel()(joblib.delayed(f)(x) for x in xs)
    GridSearchCV(model, grid, n_jobs=8).fit(X, y)
```

- Needs `joblib` (1.3 or newer) and `cloudpickle`. Batches run with cloudpickle and their
  values come back pickled, so the backend needs `trust_hosts=True`, given to
  `register` or to `parallel_config` (see the warning above).
- `n_jobs` jobs run at once; `n_jobs=-1` means 16, and `n_jobs=1` runs on your
  machine, as joblib always does. Since each job takes a while to start, the
  tasks are split into one batch per job; `Parallel(batch_size=N)` gives
  batches of N tasks instead.
- `packages` is `"auto"` unless you set it, so scikit-learn, NumPy and the rest
  are installed at your versions. Other keywords to `register` or
  `parallel_config` are `pogoro.function` options (`cpu`, `ram_mb`, ...).
- An error in a task is raised as `RemoteError`, and the running jobs are
  cancelled.

## Notebooks

In Jupyter, `run_many` shows its progress, and a `Job` or `Result` shows as a
short status line (status, exit code, size, cost; a `Result` adds the last
lines of output). `%load_ext pogoro` adds two magics:

```
%%pogoro --cpu 2 --packages numpy,pandas
import numpy as np
print(np.arange(10).sum())
```

runs the cell as a job and prints its output as it comes; interrupting the
cell cancels the job. Options: `--gpu-enabled`, `--cpu N`, `--ram-mb N`,
`--packages a,b` (or `--packages auto`), `--runtime NAME`, `--timeout SECONDS`.
The cell runs on its own, so it sees none of the notebook's variables.
`%pogoro_status JOB_ID` shows a job's status and cost.

## Async

`pogoro.aio.AsyncClient` has every method of `Client` as a coroutine. `wait`,
`follow`, `invoke` and `logs` poll with `asyncio.sleep`, `run_each` is an
async generator, and the rest run the synchronous call in a worker thread.
Cancelling a task in `follow` or `invoke` cancels the job, also while
`invoke` is still submitting it.

## Types

The package ships type information (`py.typed`) and passes `mypy --strict`
(the CUDA fallback module, `pogoro.accel`, is left out: it patches untyped
libraries at run time).

## Errors

API errors raise `pogoro.PogoroError` with `status`, `code` and `message`.
`WaitTimeout`, `JobFailed`, `BudgetExceeded`, `KeyLimitExceeded`,
`IdempotencyKeyReused` and `pogoro.remote.RemoteError` are subclasses.

## Artifacts

```python
pid = client.default_project_id()
art = client.upload_file(pid, "data.bin", "data.bin")
client.list_artifacts(project_id=pid)          # newest first, with size_bytes and digest
client.download_file(art, "copy.bin")          # streamed to disk, checked against size and SHA-256
data = client.download_artifact(art, max_bytes=16 << 20)
```

A download cut off on the way raises `PogoroError` (`connection`), and
`download_file` leaves no file behind when it fails.

## Security

See [SECURITY.md](https://github.com/Pogoro-dev-1/pogoro-sdk-python/blob/main/SECURITY.md)
for what the SDK trusts, how it handles your key, and how to report a
vulnerability.

## Marketplace tools

`pogoro.toolkit` reads the context the CLI passes to an installed tool:
`toolkit.token()`, `toolkit.context()` and `toolkit.client()`. Like `Client`,
`toolkit.client()` refuses plain `http://` to anything but your own machine
unless you pass `allow_insecure=True`.

## Tests

```
python -m unittest discover -s tests
```

See [CONTRIBUTING.md](https://github.com/Pogoro-dev-1/pogoro-sdk-python/blob/main/CONTRIBUTING.md).

The tests need no network and no server: they run against local fakes.
The relay tests that need `cryptography` are skipped without it.

## License

Apache License 2.0. See
[LICENSE](https://github.com/Pogoro-dev-1/pogoro-sdk-python/blob/main/LICENSE) and
[NOTICE](https://github.com/Pogoro-dev-1/pogoro-sdk-python/blob/main/NOTICE).

