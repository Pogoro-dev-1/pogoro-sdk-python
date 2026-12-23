# Changelog

## 0.5.2 (2026-12-22)

### Fixed

- A replayed answer is taken for a CPU job (the CPU fallback of an earlier
  submit, `job.fallback` set and no `setup_job`) only when its class does not
  start with `gpu.`, or it has no class and its CPUs are above 0, as in the
  Rust SDK. Before, any class outside `gpu.s`, `gpu.m` and `gpu.l` counted as
  a CPU job, so a replay of a GPU job of a newer class lost its `setup_job`
  and was said to have run on CPUs. An answer with neither a class nor CPUs
  is left unlabelled. A `submit` body whose class starts with `gpu.` is
  checked the same way.
- A setup job whose status is `lost` or `preempted` is still used: the
  coordinator requeues both, so they no longer move a call to the next setup
  key (`:2`, `:3`) or, on a redelivery, to the next key's lookup.
  `TERMINAL_STATUSES` is unchanged. A redelivery whose earlier submit came
  from an older client that treated a lost or preempted setup job as dead
  (and moved to `:2`) may raise `IdempotencyKeyReused` until that setup job
  ends (while it is lost, preempted, or requeued and not yet finished).

### Documentation

- The coordinator answers a key that has no record of its own with the job
  stored under `key:cpu` (where 0.5.0 sent the CPU fallback), whatever the
  body. So until that record expires, a call with such a key for another job
  gets that CPU job back (`job.replayed` True), and no job of the caller's is
  submitted, but a GPU call with packages may first send its setup job. The
  README and the 0.5.1 notes said a later call with the key for another job
  never gets the earlier job; that holds for the SDK's own resend only.
- A redelivery whose setup job failed: preparing it may first send the next
  setup key (`:2`, `:3`), and once `:1` to `:3` have all failed it raises
  `setup_failed`. The job it gets back reads as first stored (`job.status`
  is `waiting`); `wait` and `follow` show it `cancelled` with
  `failure_reason` `dependency_failed`.
- A docstring said a job's outputs are listed from the moment it starts.
  The server lists an output's artifact only once its job has succeeded.

### Build

- `make dist` now writes the same sdist bytes for the same source: it sets
  every member's time to `SOURCE_DATE_EPOCH`, clears owners, fixes modes and
  order, and fixes the gzip header. Before, each build had a new sdist sha256,
  so a rebuild broke the sdist hash pinned in `marketplace/`. `make publish`
  no longer rebuilds: it uploads `dist/` only when its hashes are the ones
  pinned in the committed `marketplace/`.

## 0.5.1 (2026-12-20)

### Security

- API requests never follow redirects. A 3xx now raises `PogoroError` with
  code `redirect_refused` and names the target host. Before, urllib followed
  it and copied the `Authorization` header (your API key) to whatever host the
  `Location` named. The key is also sent as an unredirected header.
- A `Client` or `AsyncClient` can no longer be pickled. `pickle` and
  cloudpickle raise `TypeError`, so a client captured in a closure, or passed
  as an argument of a remote function, no longer ships your API key to the
  host that runs the job. `copy.copy` still works. This also means a
  `Client` passed to local `multiprocessing` or joblib/loky workers now
  raises `TypeError`: make a `Client()` inside the worker instead.
- `pogoro.toolkit.client()` no longer allows plain `http://` by default. It
  refuses http to anything but a loopback address, as `Client` does; pass
  `allow_insecure=True` for a test server.
- Presigned storage URLs must be https, unless `allow_insecure=True` or the
  address is loopback. They never get the API key, and are never redirected
  (`redirect_refused`).
- A TLS certificate that does not verify raises `PogoroError` with code
  `tls`. It is no longer retried or waited out as a passing failure.
- Job, project, artifact, secret and key ids are quoted in URL paths,
  relay paths included.
- A storage error no longer copies the store's answer into the
  `PogoroError` message, since a store or proxy can echo the presigned URL
  with its signature. The message keeps the HTTP status and an S3-style
  error `<Code>` only.
- The SDK never cancels setup jobs. A setup job's key comes from its package set
  (`pgr-setup:<sha256>`), so all calls with the same packages share one setup
  job within the idempotency window, and its output (the package cache) is
  reused. A GPU submit that is refused after its setup job was sent leaves
  that setup job running; it may bill for up to about an hour of 2-CPU time.
- Idempotency keys starting with `pgr-setup:` or ending in `:cpu` are
  refused (`ValueError`): they are reserved for keys the SDK makes, so a
  caller's key cannot collide with a setup job. A key with a trailing
  newline is refused too.
- An answer cut off before its `Content-Length` raises `PogoroError` with
  code `connection` (and is retried where a read is), instead of being
  taken as the whole body. This covers API answers, `download_artifact` and
  `download_file`.
- `download_file` checks the file against the artifact's listed size and
  SHA-256 (`GET /artifacts/{id}`) (`size_mismatch`, `digest_mismatch`), and refuses an artifact that
  lists neither (`invalid_response`). A failed download leaves no file.
- Answers are capped:
  - an API answer at 64 MiB (`response_too_large`);
  - a remote function's result at 1 GiB, checked against its listed size
    before it is read (`result_too_large`).
- New `SECURITY.md` covers:
  - how to report a vulnerability;
  - what the SDK trusts: the coordinator is trusted, hosts and relays are not;
  - relay list pinning and `trust_hosts` pickles;
  - API key handling;
  - why reused GPU package artifacts are only as trustworthy as the host that
    built them.

### Fixed

- Waiting is now robust to network blips. In `wait`, `follow`, `invoke`,
  `run_many`, remote functions and `AsyncClient`, a status read that fails
  for a passing reason (connection, timeout, 429, 5xx) is retried with capped
  backoff until the caller's timeout, and never cancels the job. A 401, 403
  or 404 is raised without cancelling. A job is cancelled only on the
  timeout, an interrupt (or a cancelled task), or the budget. In `run_many`,
  one item's passing submit failure is retried under the same key and no
  longer cancels the whole batch. Each status read, retries included, ends
  by the wait's deadline, so a hanging server no longer stretches it.
- A malformed job answer (an empty, `null`, list or html 2xx body, or one
  missing `id` or `status`) raises `PogoroError` (`invalid_response`)
  instead of a raw `TypeError`. `get`, `list` and `logs` check what they are
  given, and a wait treats such an answer as passing, so it no longer
  cancels a paid job.
- `run_many`: only the deadline, the budget, an interrupt or closing the
  batch cancels the jobs still running. Another item's error (a refused
  submit, a 404) stops new submits and lets the running jobs finish before
  it is raised. Waiting for a free slot under the key's limit of jobs at
  once ends at the item's `timeout`. A submit sent again (after a passing
  failure or a key limit) reuses the same relay transfer, so its body and
  relay key stay the same and the coordinator replays it. A failed relay
  delivery (whose job was cancelled) is not sent again. Once another item's error has
  stopped the batch, a later timeout, budget overrun or interrupt still
  cancels the jobs that are running (the first error is the one raised).
- Changes to GPU package setup jobs (the same design in the Node and Rust
  SDKs):
  - A setup job's key is `pgr-setup:` and the SHA-256 of its canonical body
    (sorted keys, no whitespace, UTF-8), so it depends only on the package
    set and project, never on the caller's key. Every call, item, retry,
    redelivery and process with the same packages gets the same setup job,
    and a key always sends the same GPU body.
  - A setup job is sent as exactly the canonical JSON its key is hashed
    from (the server hashes raw request bytes), so the Node, Rust and Python
    SDKs share one setup job. Main-job bodies are sent byte for byte as in
    0.5.0, so a redelivery from 0.5.0 still replays.
  - A replayed setup job's status is read. Queued or running is used, and
    so is succeeded while its packages are stored; failed, cancelled,
    unknown (404), or succeeded with its packages gone moves to
    `pgr-setup:<sha256>:2`, then `:3`, and then the call raises
    `setup_failed`, naming the last setup job (`details["job_id"]`); change
    the package set, or retry after the idempotency window. A status that
    cannot be read is raised.
  - Whether the packages are stored is decided only by a definite answer: a
    name missing from the listing, a 404 for its file (S3's `NoSuchKey`), or
    a 403 whose S3 code is `NoSuchKey`; a 416 is an empty file, which is
    stored. Any other 403 (an expired or skewed signature, a policy, a
    firewall) is raised, and a passing storage error is retried and then
    raised: neither is read as "not stored", which would send a body that
    differs from an earlier try's. A storage error's S3 code is in
    `details["storage_code"]`.
  - Concurrent calls of one client that need the same packages share one
    lookup; when it fails, every call waiting on it gets its error.
  - The SDK never cancels a setup job (see Security).
  - A keyed GPU submit with packages answered `idempotency_key_reused` is
    sent again only as the same request with another setup job (built the
    same way, so the same bytes), and only when it is the body this client
    built for that key: a later call with the key for another job (other
    command, no packages, a `submit` body) raises, and the SDK's resend never
    gets it the earlier job. (The coordinator itself answers a key that has
    no record of its own with the job stored under `key:cpu`, whatever the
    body; see the upgrade note below and 0.5.2.)
  - Redelivering a key after its setup job succeeded (the packages are now
    stored, so the new body has no setup job): the SDK sends the body that
    waited for `pgr-setup:<sha256>`, then `:2`, `:3` (a failed one
    included), and the redelivery gets its job back. Finding each takes a
    POST of its key: when there was none (a key reused for a changed GPU
    body, or the first upgrade redelivery of a keyed GPU job with packages),
    it makes one and stops. A later key is tried only after the one before
    ended, so each redelivery makes at most one setup job, and a package set
    never has more than its three keys' setup jobs per idempotency window.
    Any other answer to that POST (a 429 or 408, a key limit) is raised,
    not read as "no setup job".
  - The other way round: redelivering a key after its packages were gone
    (deleted or expired, so the new body waits for a new setup job): the
    SDK sends the body without a setup job, then the bodies that waited for
    each earlier setup key it found dead (at most 3 POSTs). The key has a
    record, so those replay or are refused and make no job; preparing the
    redelivery may itself have made the next setup job (`:n`).
  - So a redelivery whose setup job failed gets its job back (it does not
    run: its setup job failed) instead of `idempotency_key_reused`. Preparing
    it may first send the next setup key (`:2`, `:3`), and once `:1` to `:3`
    have all failed it raises `setup_failed` instead. The job comes back as
    first stored (`job.status` reads `waiting`); `wait` and `follow` show it
    `cancelled` with `failure_reason` `dependency_failed` (corrected in 0.5.2).
  - A key whose earlier submit fell back to CPUs gets its CPU job back,
    before either resend above is tried, so those never make a setup job.
    The GPU body is prepared first, though: when no setup job of its
    packages exists the redelivery sends one (`:1`), and when that key's
    setup job has since died or lost its packages it sends the next one
    (`:2`), before the CPU job comes back.
- Cancelling a job (`cancel`, and every cancel the SDK sends) is retried on
  a dropped connection or a 5xx, like a read.
- `logs` stops when the server does not move past `after_seq` (it skips
  chunks it was already given), and `follow` stops reading logs at its
  deadline, so a misbehaving logs endpoint cannot keep them running.
- The CPU fallback is sent under the GPU submit's own idempotency key (a
  refused submit stores nothing), not `key:cpu`. When a GPU submit is
  answered `idempotency_key_reused`, the CPU body is sent under that key, so
  retrying a call that fell back earlier returns its CPU job. If the CPU body
  is reused too, the GPU error is raised. `fallback_idempotency_key` is kept
  but no longer used. Upgrade note: a key whose CPU fallback ran on 0.5.0
  (under `key:cpu`) and is redelivered on 0.5.1 gets that CPU job back: the
  coordinator answers a key with no record of its own with the job stored
  under its `key:cpu` key, so nothing new starts. It does so whatever the
  body, so a call with that key for another job gets that CPU job back too
  (corrected in 0.5.2). A replayed CPU job for a
  GPU body (`gpu=True` or automatic) says so in `job.fallback`, and has no
  `setup_job`.
- Upgrade note: 0.5.0 and older sent a GPU job's setup job under a random
  key, so a redelivery on 0.5.1 of a keyed GPU job with packages made by
  0.5.0 cannot find it. Every such redelivery of that key is answered
  `idempotency_key_reused` (the first one also sends the setup job of those
  packages under its new key); use a new key for that job.
- Remaining edge: a keyed submit whose packages or options changed between
  tries (a different body) still raises `IdempotencyKeyReused` (unless the
  key's only record is a 0.5.0 `key:cpu` fallback, whose CPU job the
  coordinator returns whatever the body; corrected in 0.5.2). Use a new key
  for a changed job.
- `Retry-After` is honoured only up to `retry_max`, and only as plain ASCII
  delay-seconds. HTTP dates and negative, infinite, NaN, `1_000`,
  non-ASCII-digit and unreadable values are ignored.
- `Client` checks its settings: `max_retries` must be a whole number from 0,
  `retry_base` and `retry_max` finite numbers from 0 (`ValueError`). Timeouts
  that are NaN raise `ValueError`; absurd ones (infinity, `1e308`) are
  clamped to 30 days instead of overflowing.
- `follow` and `AsyncClient.follow` keep only contiguous output. A log chunk
  larger than `max_output_bytes` keeps its own tail, cut at a UTF-8
  character boundary, and is never joined to text that came before it.
- Cancelling an `AsyncClient.invoke` task while its submit runs now cancels
  the job it made. Before, the job kept running.
- `socket.timeout` on Python 3.9 is treated as a timeout and retried.
- A successful answer that is not JSON raises `PogoroError`
  (`invalid_response`) instead of `json.JSONDecodeError`.
- Relayed delivery is bounded: 6 hours in all, and a relay stream is dropped
  after 60 s with nothing moving either way. Past 6 hours, durable inputs are
  left to the store copy and direct ones raise `relay_timeout`. When delivery
  fails or is interrupted, the job is cancelled at once (before, only after
  the store copy finished uploading), the store copy is stopped, and the
  error carries `details["job_id"]`.
- A relayed or stored upload lists the project's artifacts once per
  transfer, not once per file.
- The test suite closes its sockets, so it raises no `ResourceWarning`.
- `mypy --strict` passes on macOS too (`os.sched_getaffinity` is Linux-only).

### Added

- `Client(transfer_timeout=60.0)`: uploads and downloads to storage have no
  total time limit. They fail only after this many seconds without progress
  (a PUT gets at least 600 s, more for a large body).
- `client.download_file(artifact_id, path)` streams an artifact to disk.
- `client.download_artifact(..., max_bytes=)`.
- `client.list_artifacts(project_id=)`.
- `AsyncClient` now has every `Client` method, including a native
  `follow` that polls with `asyncio.sleep`.
- `pogoro._version` is the one source of the version: `pyproject.toml`, the
  User-Agent and `pogoro.__version__` all read it.
- Package metadata: the `Typing :: Typed` and `Development Status`
  classifiers, plus Documentation and Changelog URLs.
- `CONTRIBUTING.md`, and CI that runs the tests on Python 3.9 to 3.13
  (Linux and macOS, with and without extras), plus `mypy --strict`, the
  build and `twine check`. Dependabot is configured. mypy is pinned in CI.
- `MANIFEST.in`: the sdist carries the tests, their fixtures and shared
  files, the examples and docs, so its tests run from the unpacked sdist.

### Docs

- Changes to the README:
  - The README states what cancels a job and what is retried, the trust model
    of relayed transfer, and the reuse of GPU package artifacts.
  - It notes that remote calls leave artifacts behind (the API has no artifact
    delete or paging).
  - The "Moving from the old SDK" section is gone.
  - Links are absolute, so they work on PyPI.
- Examples take the API key from `PGR_API_KEY` instead of the source.

## 0.5.0 (2026-12-20)

First release on PyPI, under the Apache License 2.0. It includes:

- `run`, `invoke` and `follow`
- runtimes
- Auto job size
- GPU mode with the CUDA fallback (`pogoro.accel`), and handling of CUDA
  libraries and their packages
- `run_many` and `run_each`
- remote functions (`pogoro.function`), `pogoro.Executor` and the joblib
  backend
- notebook helpers and `pogoro.aio`
- local files as job inputs, through the store or an end-to-end encrypted
  relay
- retry-safe submits with idempotency keys
- API key limits, schedules and `pogoro.export`
