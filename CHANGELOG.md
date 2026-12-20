# Changelog

## 0.5.0 (2026-12-20)

- First release on PyPI, under the Apache License 2.0.


- Relayed transfer of job inputs.
  `run` and `submit` take `uploads={local file: job path}` and
  `transport="store"` (default: the files are uploaded as `upload-...`
  artifacts first, as `pgr run --upload` does), `"relay"` or `"auto"`, with
  `inputs_mode="durable"` (default) or `"direct"`. Relay streams the files to
  the host through a Pogoro relay, end-to-end encrypted with a fresh X25519
  key per job, byte-compatible with Pogoro's own client: the signed relay
  list from `GET /v1/relays` is verified (Ed25519, `PGR_RELAY_TICKET_PUBLIC_KEYS`
  pins the keys), only listed relay names are dialed (never an IP literal),
  relays are ranked by TCP round trip and reached over TLS 1.3 pinned by the
  list's SPKI SHA-256 (QUIC is not used), tickets come from
  `POST /v1/jobs/{id}/relay-ticket`, then Noise_KK_25519_AESGCM_SHA256 with
  key confirmation and the xfer framing (4 MiB chunks, offsets, resume from
  the host's last acknowledgement). Three rounds over every relay, then the
  durable store copy (uploaded in the background) or an
  `inputs_unavailable` error for direct; fallbacks are reported with
  `POST /v1/jobs/{id}/transfer`. `auto` uses the store when the server
  answers 404, the list does not verify, no relay answers, `cryptography` is
  missing, or the job also takes stored artifacts or can run as parts. A
  relayed `run` returns once the inputs are delivered. New
  `Job.transfer` and `Job.transfer_note`; new module `pogoro.relay`; new
  extra `pogoro[relay]` (cryptography); the default install is unchanged.
  Outputs still come back through the store.

- Input manifest and uploads in parts.
  New module `pogoro.uploads`: `job_input(artifact, path, data)` (or `size=`
  and `sha256=`) makes an `inputs[]` entry with the uploaded bytes' `size` and
  `sha256` (64 lower-case hex), left out when the path breaks the coordinator's
  manifest rules (`input_path_ok`); remote functions send them for their
  payload. `upload_artifact` uploads in 64 MiB parts through
  `POST /v1/artifacts/{id}/multipart` when the create answer's
  `multipart_above_bytes` is set and the data is larger (each part PUT with the
  signed length and SHA-256, retried twice with fresh URLs, the upload aborted
  on any failure, no presigned URL in an error); otherwise the single PUT is
  unchanged. New `Client.upload_file(project_id, name, path)` streams a local
  file. New failure reasons as constants: `FAILURE_INPUT_DIGEST_MISMATCH`
  (`input_digest_mismatch`) and `FAILURE_EGRESS_GATEWAY_PREFIX`
  (`egress_gateway_unavailable:`). The `video_batch` example sends the
  manifest fields.

- Pogoro has no organizations, only single-owner accounts: docstrings say "your account" instead of "the org", the
  `org:admin` scope is called `account:admin`, and `default_project_id`'s
  `no_project` error says your account should have a default project. No
  method or type changes; whoami's `org` and `org_id` wire fields are
  unchanged.

- Splitting is Pogoro's decision, never the caller's:
  `run` sends `splittable` on its own for a CPU job whose command or
  `sources` name `PGR_PART_INDEX` or `PGR_PART_COUNT`, with no part size or
  count, and Pogoro splits it only when no single machine can run it whole.
  `parts=`, `min_part_ram_mb=`, `max_parts=` and `splittable=` are ignored
  with a `DeprecationWarning`. New `pogoro.client.mark_parts`; `split_fields`
  is deprecated.

- `pogoro.Executor(client=None, parallel=4, **options)`: a
  `concurrent.futures.Executor` whose `submit` and `map` run each call as a
  remote function job, so code written for `ProcessPoolExecutor` runs
  unchanged (`max_workers=` is accepted too). Its futures (`JobFuture`, with
  `job_id`) cancel their job on `cancel()`, even while it runs;
  `shutdown(cancel_futures=True)` and an error in a `with` block cancel the
  running jobs as well as the pending ones.
- `pogoro.joblib`: `register()` adds the joblib backend `"pogoro"`
  (joblib 1.3 or newer), so `joblib.parallel_config(backend="pogoro",
  n_jobs=8)` runs `Parallel` batches, and scikit-learn's `n_jobs`, as jobs
  through `Executor`. One batch per job unless `Parallel(batch_size=...)`;
  `packages="auto"` by default; values come back pickled, so it needs
  `trust_hosts=True`. New extras `pogoro[joblib]` and `pogoro[progress]`.
- `packages="auto"` on `run`, `invoke`, `run_many`, `prepare`, `plan` and
  `pogoro.function`: installs the packages the code imports (the command and
  `sources`; a function's source and the modules its cloudpickle payload
  names), pinned to the versions installed here, without the standard
  library, what the runtime image has, local modules and this SDK; packages
  installed from a folder or version control are left out with a warning.
  `packages="requirements.txt"` (or `pyproject.toml`, `pylock.toml`,
  `uv.lock`) installs what the file lists, with environment markers applied.
  From `uv.lock`: the project's dependencies at their locked versions, found
  by following each dependency whose marker holds for a Linux job on your
  Python version (the same list as `uv export --no-dev`); optional
  dependencies with `pogoro.packages.from_file(path, extras=[...])`; the
  project itself and packages from a folder or version control are left out
  with a warning. New module `pogoro.packages`.
- cloudpickle calls ship functions from your own modules (not installed, or
  installed from a local folder) by value, since the job could not import them.
- Results as they finish: `run_many(..., ordered=False)` returns results in
  completion order; `Client.run_each(...)` (and `pogoro.run_each`) yields each
  `Result` as its job ends, and `AsyncClient.run_each` is the async generator.
  Leaving the loop early cancels the running jobs. `Result.index` is the
  item's place in the list. A job submitted while a batch was being stopped is
  now cancelled at once.
- Notebooks: `run_many(progress=True)` shows finished, failed and cost (tqdm
  when installed, else one stderr line), on by default in Jupyter only. `Job`
  and `Result` have `_repr_html_`. `%load_ext pogoro` adds `%%pogoro
  [--gpu-enabled] [--cpu N] [--ram-mb N] [--packages a,b|auto] [--runtime R]
  [--timeout S]`, which runs the cell as a job and prints its output, and
  `%pogoro_status JOB_ID`.
- Typing: the package ships `py.typed`; public functions are annotated and
  `mypy --strict pogoro` passes (config in `pyproject.toml`; `pogoro.accel` is
  excluded).
- The CUDA fallback shim is now byte-identical on every Python version (the
  gzip header's OS byte is fixed), so the pinned `accel_shim.b64` matches on
  Python 3.9 to 3.12 too. Tested on Python 3.9 to 3.13.

- CUDA libraries: `pogoro.cuda_libs` holds a table (`cuda_libs.json`, copied to
  `tests/shared/cuda_libs.json` for the other SDKs and the CLI) of CUDA-native
  libraries: how to find each one, how it runs without a GPU (`standin`,
  `native` or `none`) and its CUDA 12 package. `cuda_libs.detect(command,
  files, packages)` finds them; `run` uses it on the command, `packages` and
  `sources=` (now accepted without `resources="auto"`).
- GPU jobs can have packages: `run` installs them in a setup job on the same
  image (network limited to the registries) and the GPU job waits for it
  (`after`) and unpacks them; CPU-only spellings become CUDA 12 builds
  (`cupy` to `cupy-cuda12x`, `onnxruntime` to `onnxruntime-gpu`, ...), and
  libraries the code imports but the runtime lacks are added. The result is
  reused by hash of image, architecture and packages. `Job.setup_job` names
  the setup job; `invoke` and `run_many` show its output when it failed. Over
  512 MiB packed is refused with a pointer to building an image.
  `pogoro.function(gpu=True, packages=...)` works the same way.
  `gpu_enabled=True` now tries a GPU for jobs with packages too.
- Refusals before submit: a job that would run on CPUs (`emulate_gpu`, or
  `gpu_enabled` with no GPU or a refused GPU) with a library that needs a real
  GPU raises `PogoroError` code `gpu_required`, naming the library.
- CUDA fallback (shim version 2): CPU stand-ins, loaded only when imported and
  only with no CUDA GPU: CuPy as NumPy/SciPy, Numba's CUDA simulator,
  Triton's interpreter, ONNX Runtime without the CUDA and TensorRT providers,
  DALI on its CPU operators with a CPU video reader (PyAV or OpenCV),
  xFormers and FlashAttention attention through PyTorch SDPA, TensorFlow and
  JAX on the CPU, Faiss GPU indexes as CPU indexes, NVML, and in a job an
  `nvidia-smi` that describes the emulated device. `accel.status()` lists the
  stand-ins; `disable()` also restores the environment.
- Auto picks a GPU class for code using a library from the table that only
  runs with CUDA (new cases in `tests/shared/auto_cases.json`).
- Retry-safe submits: every job submit sends an `Idempotency-Key` header (a
  random key per submit, the same on all its retries), so submits are now
  retried on connection errors and 500/502/503/504 as well as 429, without
  starting a job twice. `run(..., idempotency_key=...)` (and `invoke`,
  `run_many` item dicts, the new `Client.submit(body)`) sends your own key;
  `Job.replayed` says the coordinator answered with a job it already had;
  422 `idempotency_key_reused` raises `IdempotencyKeyReused`. The CPU job sent
  after a refused GPU submit uses the key plus `:cpu`. 429
  `key_limit_reached` and `quota_exceeded` are still never retried.
- Split jobs: `run(..., parts=N)` sends `splittable`, `max_parts` N and
  `min_part_ram_mb` (`ram_mb / N` unless given); CPU jobs only. Inside the
  job, `pogoro.part()` gives `(index, count)` from `PGR_PART_INDEX` and
  `PGR_PART_COUNT` ((0, 1) when not split) and `pogoro.my_share(items)` this
  part's slice. `Job` gains `splittable`, `max_parts`, `min_part_ram_mb`,
  `split_note` and `parts` (`JobPart`); `client.logs(job_id, part=N)` reads
  one part.
- `pogoro.export`: `to_onnx(model, example_inputs, path)` and
  `onnx_session(path)` (OpenVINO when installed, else ONNX Runtime's CPU
  code). Optional dependencies, imported only when used.
- `examples/video_batch.py`: a trained model over a folder of videos with
  `run_many`, `gpu_enabled=True` and a budget, estimated before submitting
  from the CPU throughput measured in `docs/cpu-throughput.md`
  (`scripts/cpu-throughput.py`).

## 0.4.0 (not released on its own; included in 0.5.0)

- GPU mode: `gpu_enabled=True` on `Client`, `run`, `invoke`, `plan`,
  `run_many` and `pogoro.function` (or `PGR_GPU_ENABLED=1`) runs a job on a GPU
  when one fits and otherwise on CPUs with its GPU code still working (no GPU
  price, packages to install, or a GPU submit refused). `Job.fallback` says
  why. `emulate_gpu=True` always uses CPUs. `gpu=` is unchanged.
- `pogoro.accel`: the CUDA fallback, also for local use (`enable()`): moves
  CUDA tensors and modules to MPS, XPU or the CPU, answers `torch.cuda`, maps
  CUDA autocast and GradScaler, sets thread counts from the CPU quota, and
  keeps `torch.compile` working. Standard library only; jobs receive it as
  `sitecustomize.py` (pinned for the other SDKs in
  `tests/shared/accel_shim.json`, regenerated by `scripts/accel-shim.py`).
- New runtime `pytorch-cpu`: the `pytorch` image on CPUs.
- Parallel jobs: `Client.run_many` / `AsyncClient.run_many` /
  `pogoro.run_many` and `RemoteFunction.run_many`, with `parallel`, a total
  `max_cost_usd`, `keep_going` and `on_done`; results in order; waits out an
  API key's limit of jobs at once.
- API key limits: `KeyLimitExceeded` for 429 `key_limit_reached` (`.limit`);
  429 `key_limit_reached` and `quota_exceeded` are no longer retried.
  `client.key_usage()`, `list_keys`, `create_key` (default scopes
  `DEFAULT_KEY_SCOPES`), `update_key`, `delete_key`.

## 0.3.0 (not released on its own; included in 0.5.0)

- Auto job size: `run(..., resources="auto")` (and `invoke`, `pogoro.function`)
  picks the runtime, `cpu`, `ram_mb` and, for CUDA code, a GPU class from the
  command, `packages`, `sources` and `data_bytes`. It fills only what you left
  unset. The pick and its estimated price, from the public `GET /v1/job-size`,
  go to `on_estimate` before anything is sent (printed to stderr by default;
  return False to send nothing). `client.plan(...)` shows the pick without
  sending. The rules match the desktop app and the Node and Rust SDKs
  (`tests/shared/auto_cases.json`).
- The package is now `pogoro` (import `pogoro`) and the error class is
  `PogoroError`. The old import name, error class name, environment prefix and
  settings folder are gone, matching the hard cut in the Pogoro server and CLI.
- `Client()` needs no arguments: it reads `PGR_SERVER` and `PGR_API_KEY` (or
  `PGR_TOKEN`), then the CLI's saved sign-in (`~/.pogoro/config.json`) for its own
  server. Plain `http://` is refused except to loopback (`allow_insecure=True`).
- Runtimes instead of images: `python`, `python-3.12`, `python-3.13`,
  `datascience`, `node`, `ubuntu`, `cuda`, `pytorch`. `client.run("echo hi")`
  needs no image; the default is `python`, not `alpine:3`.
- `packages=` installs from PyPI or npm when the job starts, with network
  limited to the registry; `gpu=True` / `"m"` / `"l"` picks a GPU class and a
  CUDA runtime.
- `invoke()` (and `pogoro.invoke`) runs, streams logs, waits, and returns a
  `Result` with output, exit code and cost. It cancels the job on timeout,
  interrupt or `max_cost_usd`.
- Costs: `Job.cost_micros`, `Job.cost_usd`, `format_usd`, `client.spend()`,
  `client.billing()`. `client.whoami()` checks a key.
- `Job.cost_micros` (and so `Result.cost_usd` and `client.spend()`) reads the
  running cost for finished jobs too. It used to read `estimated_cost_micros`,
  which is the job's maximum cost until the host reports usage (after the job
  is already finished) and stays the maximum for a job cancelled before it ran,
  so a short `invoke` reported its timeout's full price.
- `@pogoro.function` takes `runtime`, `packages` and `gpu`; a cloudpickle call
  installs the caller's cloudpickle version in the job.
- `client.run(image, command)` keeps working.
