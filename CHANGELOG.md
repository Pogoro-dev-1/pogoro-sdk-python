# Changelog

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
- Idempotency keys ending in `:setup`, `:setup:N` or `:cpu` are refused
  (`ValueError`): they are reserved for the keys the SDK derives, so a
  caller's key cannot collide with a GPU job's setup job. A key with a
  trailing newline is refused too.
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
  delivery (whose job was cancelled) is not sent again.
- Changes to GPU package setup jobs:
  - A setup job is sent with the GPU job's key plus `:setup`, so a retried
    submit gets the same setup job back.
  - A key always sends the same GPU body.
  - GPU jobs of one client that need the same packages share one setup job
    while it runs (a failed one is replaced).
  - A caller holds a shared setup job from the moment it looks it up.
  - A setup job is cancelled only when this client created it (not a keyed
    replay of an earlier one; a replay of our own lost first answer still
    counts as ours), no job that waits for it was sent, nobody else holds
    it, and the last submit that needed it was definitely refused (a 4xx
    answer to a submit whose every try was answered). A lost or garbled
    answer, a 429 or key limit, an interrupt, or a 4xx that follows a lost
    answer or a 5xx on an earlier try never cancels it, since the GPU job
    may be stored; such a setup job is then kept for good, so a later
    refusal under the same key cannot cancel it either. An
    `idempotency_key_reused` answer cancels only a setup job this client
    surely made (not one it took over from a replay).
  - A key is never left bound to a setup job that failed or was cancelled.
    When the `:setup` replay is a failed, cancelled or unknown setup job, the
    next one is sent under `:setup:2`, `:setup:3` (up to 8, hashed down to
    128 characters).
  - Redelivering a key in a new process after its setup job succeeded (the
    packages are now stored, so the new body has no setup job) is answered
    `idempotency_key_reused` by the server. The SDK then finds the earlier
    setup job by its keyed replay and sends the body that waited for it, so
    the redelivery gets its job back. A key whose earlier submit fell back
    to CPUs gets its CPU job back first, without any setup job being sent.
- The CPU fallback is sent under the GPU submit's own idempotency key (a
  refused submit stores nothing), not `key:cpu`. When a GPU submit is
  answered `idempotency_key_reused`, the CPU body is sent under that key, so
  retrying a call that fell back earlier returns its CPU job. If the CPU body
  is reused too, the GPU error is raised. `fallback_idempotency_key` is kept
  but no longer used. Upgrade note: a key whose CPU fallback ran on 0.5.0
  (under `key:cpu`) and is redelivered on 0.5.1 can start a second CPU job,
  since 0.5.1 no longer looks at `key:cpu`.
- Remaining edge: a keyed submit whose packages or options changed between
  tries (a different body) still raises `IdempotencyKeyReused`. Use a new
  key for a changed job.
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
