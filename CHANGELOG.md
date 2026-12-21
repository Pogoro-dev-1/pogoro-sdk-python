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
  host that runs the job. `copy.copy` still works.
- `pogoro.toolkit.client()` no longer allows plain `http://` by default. It
  refuses http to anything but a loopback address, as `Client` does; pass
  `allow_insecure=True` for a test server.
- Presigned storage URLs must be https, unless `allow_insecure=True` or the
  address is loopback. They never get the API key, and are never redirected
  (`redirect_refused`).
- A TLS certificate that does not verify raises `PogoroError` with code
  `tls`. It is no longer retried or waited out as a passing failure.
- Job, project, artifact and secret ids are quoted in URL paths.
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
  longer cancels the whole batch.
- Changes to GPU package setup jobs:
  - A setup job is sent with the GPU job's key plus `:setup`, so a retried
    submit gets the same setup job back.
  - A key always sends the same GPU body.
  - GPU jobs of one client that need the same packages share one setup job
    while it runs (a failed one is replaced).
  - A setup job is cancelled only when this client created it (not a keyed
    replay), no job that waits for it was sent, and the last submit that
    needed it gave up.
- The CPU fallback is sent under the GPU submit's own idempotency key (a
  refused submit stores nothing), not `key:cpu`. When a GPU submit is
  answered `idempotency_key_reused`, the CPU body is sent under that key, so
  retrying a call that fell back earlier returns its CPU job. If the CPU body
  is reused too, the GPU error is raised. `fallback_idempotency_key` is kept
  but no longer used.
- `Retry-After` is honoured only up to `retry_max`. HTTP dates and negative,
  infinite, NaN and unreadable values are ignored.
- `socket.timeout` on Python 3.9 is treated as a timeout and retried.
- A successful answer that is not JSON raises `PogoroError`
  (`invalid_response`) instead of `json.JSONDecodeError`.
- Relayed delivery is bounded: 6 hours in all, and a relay stream is dropped
  after 60 s with nothing moving either way. Past 6 hours, durable inputs are
  left to the store copy and direct ones raise `relay_timeout`. When delivery fails or is
  interrupted, the job is cancelled and the error carries
  `details["job_id"]`.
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
  build and `twine check`. Dependabot is configured.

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
