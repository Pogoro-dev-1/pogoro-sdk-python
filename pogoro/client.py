"""Synchronous HTTP client for the Pogoro coordinator (standard library only)."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import ipaddress
import json
import os
import pathlib
import queue
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from . import _env
from .models import Job, LogChunk, LogPage, Result, format_usd
from .runtimes import GPU_CLASSES, RUNTIMES, build_job
from . import auto as _auto
from . import cuda_libs as _cuda_libs
from . import gpu_setup as _gpu_setup
from . import packages as _packages
from . import uploads as _uploads
from . import relay as _relay

# PRODUCTION_COORDINATOR is the production Pogoro coordinator.
PRODUCTION_COORDINATOR = "https://pogoro.net"

USER_AGENT = "pogoro-python/0.5.0"


class PogoroError(Exception):
    """The coordinator returned an error envelope or an unexpected response."""

    def __init__(self, status: int, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        # Keep structured server diagnostics available without making them part
        # of customer-facing resource models (which must not expose node data).
        self.details = dict(details or {})




class WaitTimeout(PogoroError):
    def __init__(self, job_id: str, last_status: str):
        super().__init__(0, "wait_timeout", f"job {job_id} still {last_status}")


class JobFailed(PogoroError):
    """`Result.raise_for_status()` on a job that did not succeed. `result` holds the
    job and its output."""

    def __init__(self, result: "Result"):
        job = result.job
        why = f"exit code {job.exit_code}" if job.exit_code is not None else (job.failure_reason or job.status)
        super().__init__(0, "job_" + job.status, f"job {job.id} {job.status} ({why})",
                         {"job_id": job.id, "status": job.status})
        self.result = result


class BudgetExceeded(PogoroError):
    """The job's cost passed `max_cost_usd` while waiting; the job was cancelled."""

    def __init__(self, job: Job, limit_micros: int):
        super().__init__(0, "budget_exceeded",
                         f"job {job.id} reached {format_usd(job.cost_micros)}, over the "
                         f"{format_usd(limit_micros)} limit; it was cancelled",
                         {"job_id": job.id, "cost_micros": job.cost_micros, "limit_micros": limit_micros})
        self.job = job


class KeyLimitExceeded(PogoroError):
    """The API key reached a limit set on it on the account page (429
    `key_limit_reached`): its monthly spend, jobs per day or jobs at once.
    `limit` names which one. Raise the limit or wait for it to reset; retrying
    at once does not help, so the client never retries it."""

    def __init__(self, status: int, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(status, code, message, details)
        self.limit = str((details or {}).get("limit") or "")


class IdempotencyKeyReused(PogoroError):
    """422 `idempotency_key_reused`: the idempotency key was already used, in
    the last 24 hours, for a submit with a different body. Use a new key for a
    different job; nothing was submitted."""


RETRY_STATUSES = frozenset({429, 502, 503, 504})
# A submit that carries an idempotency key is retried like a read, and on 500
# too: the coordinator answers a repeat with the job it already made.
KEYED_RETRY_STATUSES = RETRY_STATUSES | {500}
IDEMPOTENCY_HEADER = "Idempotency-Key"
REPLAYED_HEADER = "Idempotent-Replayed"
_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
# Scopes a key gets from create_key unless others are named: enough for jobs,
# remote functions (artifacts) and their secrets; never account:admin.
DEFAULT_KEY_SCOPES = ("jobs:read", "jobs:write", "artifacts", "secrets")
# A 429 with one of these codes is a limit, not load: waiting seconds does not clear it.
NO_RETRY_CODES = frozenset({"key_limit_reached", "quota_exceeded"})
# Sizes for GPU code running on CPUs: Auto's size for a model on the CPU.
FALLBACK_CPU, FALLBACK_RAM_MB = 4, 8192
# The coordinator's size for a job that names none, and its smallest part.
SPLIT_DEFAULT_RAM_MB, SPLIT_MIN_PART_RAM_MB = 2048, 128


def config_path() -> pathlib.Path:
    """Where `pgr login` saves the sign-in: ~/.pogoro/config.json."""
    return pathlib.Path.home() / ".pogoro" / "config.json"


def _saved_login() -> Tuple[str, str]:
    """(server, token) from a plain-text CLI config, or ("", ""). The newer encrypted
    config (version 2) is not read here: set PGR_API_KEY instead."""
    try:
        data = json.loads(config_path().read_text())
    except (OSError, ValueError):
        return "", ""
    if not isinstance(data, dict) or data.get("version") == 2:
        return "", ""
    return str(data.get("server") or "").strip(), str(data.get("token") or "").strip()


def _canonical(url: str) -> str:
    u = urllib.parse.urlsplit(url.strip())
    port = u.port or (443 if u.scheme == "https" else 80)
    return f"{u.scheme.lower()}://{(u.hostname or '').lower()}:{port}"


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_server_url(url: str, *, allow_insecure: bool = False) -> str:
    """The coordinator URL without a trailing slash. Plain http is allowed only for
    a loopback address unless allow_insecure=True, because the token travels in
    every request."""
    u = urllib.parse.urlsplit(str(url).strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"server URL must look like https://pogoro.net (got {url!r})")
    if u.username or u.password or u.query or u.fragment:
        raise ValueError("server URL must not carry a user name, password, query or fragment")
    if u.scheme == "http" and not allow_insecure and not _is_loopback(u.hostname):
        raise ValueError(f"refusing to send your token over plain http to {u.hostname}; "
                         "use https, or pass allow_insecure=True for a test server")
    return str(url).strip().rstrip("/")


def resolve_login(base_url: Optional[str] = None, token: Optional[str] = None) -> Tuple[str, str]:
    """Find the server and token the way the CLI does, so a signed-in machine needs no setup.

    Server: base_url, else PGR_SERVER, else the saved login's server,
    else https://pogoro.net. Token: token, else PGR_API_KEY, else PGR_TOKEN,
    else the saved login's token, but only when the server is
    the one that login belongs to, so a token never goes to another server.
    """
    saved_server, saved_token = _saved_login()
    server = (base_url or "").strip() or _env.getenv("SERVER") or saved_server or PRODUCTION_COORDINATOR
    tok = (token or "").strip() or _env.getenv("API_KEY") or _env.getenv("TOKEN")
    if not tok and saved_token and saved_server:
        try:
            same = _canonical(saved_server) == _canonical(server)
        except ValueError:
            same = False
        if same:
            tok = saved_token
    if not tok:
        raise PogoroError(0, "not_signed_in",
                          f"no Pogoro API key: set PGR_API_KEY (create one at {server.rstrip('/')}/account), "
                          "pass token=, or sign in with the CLI")
    return server, tok


class Client:
    """`max_retries` extra attempts on 429/502/503/504 and connection errors, with
    exponential backoff (`retry_base` doubling, capped at `retry_max`, Retry-After
    honored). A job submit carries an idempotency key (the `Idempotency-Key`
    header), so it is retried on connection errors and 500/502/503/504 too: the
    coordinator answers a repeated key with the job it already made instead of
    making a second one. A 429 for a key limit or quota is never retried."""

    def __repr__(self) -> str:
        # Never show the token.
        return f"Client({self.base_url!r})"

    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None, *, timeout: float = 30.0,
                 max_retries: int = 3, retry_base: float = 0.5, retry_max: float = 10.0,
                 sleep: Callable[[float], Any] = time.sleep,
                 allow_insecure: bool = False, gpu_enabled: Optional[bool] = None):
        """`Client()` with no arguments finds the server and API key on its own; see `resolve_login`.

        `gpu_enabled=True` (or PGR_GPU_ENABLED=1) turns GPU mode on for every job
        this client runs; see `run`."""
        server, tok = resolve_login(base_url, token)
        self.base_url = check_server_url(server, allow_insecure=allow_insecure)
        self._token = tok
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base = retry_base
        self.retry_max = retry_max
        self._sleep = sleep
        if gpu_enabled is None:
            gpu_enabled = _env.getenv("GPU_ENABLED").lower() in ("1", "true", "yes", "on")
        self.gpu_enabled = bool(gpu_enabled)

    # -- transport ---------------------------------------------------------
    def _request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None,
                 query: Optional[Dict[str, Any]] = None) -> Any:
        return self._exchange(method, path, body, query)[0]

    def _exchange(self, method: str, path: str, body: Optional[Dict[str, Any]] = None,
                  query: Optional[Dict[str, Any]] = None,
                  idempotency_key: str = "", timeout: Optional[float] = None) -> Tuple[Any, Any]:
        """(decoded body, response headers). A request with `idempotency_key` is
        retried like a GET, since a repeat cannot make a second job."""
        url = self.base_url + "/v1" + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", "Bearer " + self._token)
        req.add_header("Accept", "application/json")
        req.add_header("User-Agent", USER_AGENT)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if idempotency_key:
            req.add_header(IDEMPOTENCY_HEADER, idempotency_key)
        safe = method == "GET" or bool(idempotency_key)
        statuses = KEYED_RETRY_STATUSES if idempotency_key else RETRY_STATUSES
        attempt = 0
        while True:
            retry_after = None
            try:
                with urllib.request.urlopen(req, timeout=self.timeout if timeout is None else timeout) as resp:
                    raw = resp.read()
                    headers = resp.headers
                return (json.loads(raw) if raw else None), headers
            except urllib.error.HTTPError as e:
                err = _error_from(e.code, e.read())
                e.close()
                retryable = e.code in statuses and (safe or e.code == 429) and err.code not in NO_RETRY_CODES
                retry_after = _retry_after(e.headers.get("Retry-After"))
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if not safe:
                    raise PogoroError(0, "connection", str(e)) from None
                err, retryable = PogoroError(0, "connection", str(e)), True
            if not retryable or attempt >= self.max_retries:
                raise err
            delay = min(self.retry_max, self.retry_base * (2 ** attempt))
            self._sleep(max(delay, retry_after) if retry_after is not None else delay * random.uniform(0.5, 1.0))
            attempt += 1

    # -- jobs --------------------------------------------------------------
    def run(self, command: Union[str, Sequence[str]], legacy_command: Optional[Sequence[str]] = None, *,
            runtime: Optional[str] = None, image: Optional[str] = None,
            packages: Union[Sequence[str], str, None] = None,
            gpu: Union[bool, str, None] = None, resources: Optional[str] = None,
            on_estimate: Optional[Callable[["_auto.AutoPlan"], Any]] = None,
            sources: Optional[Dict[str, str]] = None, data_bytes: int = 0, gpu_enabled: Optional[bool] = None,
            emulate_gpu: bool = False, parts: Optional[int] = None, idempotency_key: Optional[str] = None,
            uploads: Union[Mapping[str, str], Iterable[Tuple[str, str]], None] = None,
            transport: str = "store", inputs_mode: Optional[str] = None,
            **options: Any) -> Job:
        """Submit a job and return at once.

            client.run("echo hello")                               # Python runtime, shell line
            client.run(["python", "train.py"], runtime="pytorch")  # GPU, torch and numpy ready
            client.run("python fit.py", packages=["numpy"])        # installs numpy first
            client.run("nvidia-smi", gpu=True)                     # CUDA image, gpu.s class

        A string runs with `sh -c`; a list runs as is. With neither `runtime` nor
        `image` the job uses the `python` runtime (the `pytorch` one with `gpu=`).
        `options` are SubmitJobRequest fields (env, cpu, ram_mb, timeout_s, ...);
        use `job_class=` for the wire field `class`. `after=` takes job ids or Job
        objects of the same account; the new job waits until they all succeed.

        `packages="auto"` installs the packages the command and `sources`
        import, pinned to the versions installed here; a path to a
        requirements*.txt, pyproject.toml, pylock.toml or uv.lock installs
        what it lists (see `pogoro.packages`).

        `resources="auto"` picks the runtime, cpu, ram_mb and (for CUDA code) a GPU
        class from the command, `packages`, `sources` ({path: source text}) and
        `data_bytes`, filling only what you left unset; see `plan`. The pick and
        its estimated price go to `on_estimate(plan)` before anything is sent
        (default: printed to stderr); return False from it to send nothing.

        GPU mode is for code written for an NVIDIA GPU. `gpu_enabled=True` (the
        client's setting when left out) runs the job on a GPU when Pogoro can
        give it one, and otherwise on CPUs through the CUDA fallback
        (`pogoro.accel`), so `.cuda()` and the rest still work; `job.fallback`
        says why it went to CPUs. `emulate_gpu=True` always uses the CPUs (for
        tests and CI). `gpu=True` asks for a real GPU only. A job on the CPU
        fallback gets 4 CPUs and 8 GiB unless you size it.

        CUDA libraries (see `pogoro.cuda_libs`) are found in the command,
        `packages` and `sources`. On CPUs, one that needs a real GPU (PyCUDA,
        TensorRT, ...) is refused before anything is sent. A GPU job that needs
        packages gets them installed first, in their CUDA 12 builds, by a
        setup job it waits for (`job.setup_job`); the next GPU job with the
        same packages reuses them.

        Whether a job runs as parts on several machines is Pogoro's decision,
        never the caller's: a CPU job whose command or `sources` read
        PGR_PART_INDEX or PGR_PART_COUNT (see `pogoro.part()`) is sent as able
        to run as parts, and Pogoro splits it only when no single machine can
        run it. `parts=` (and `min_part_ram_mb=`, `max_parts=`,
        `splittable=`) are ignored with a DeprecationWarning.

        Each submit carries an idempotency key, so a submit that failed on the
        way (a dropped connection, a 5xx) is sent again without starting a
        second job. Pass `idempotency_key=` (1 to 128 of A-Z a-z 0-9 _ . : -)
        to dedupe your own retries too, such as a queue message id: within 24
        hours the same key and the same job return the job already made
        (`job.replayed`), and the same key with a different job raises
        `IdempotencyKeyReused`.

        `uploads={"data.csv": "/work/data.csv"}` (local file to job path, or a
        list of such pairs) hands local files to the job. With
        `transport="store"` (the default) they are uploaded as artifacts first,
        as `pgr run --upload` does (a file uploaded before is not sent again).
        `transport="relay"` streams them to the host that claims the job through
        a Pogoro relay, end to end encrypted with a key made for this job, so no
        host learns your address; `"auto"` does that when the server offers it
        and uses the store otherwise (`job.transfer_note` says why). A relayed
        run returns once the inputs are delivered. `inputs_mode="durable"` (the
        default) also uploads a store copy the host takes if the relay stalls;
        `"direct"` sends them only through the relay. Relayed transfer needs
        `pip install "pogoro[relay]"`; see `pogoro.relay`. `job.transfer` is
        the path the files took. Outputs come back through the store as before.

        The old form `run(image, command)` still works.
        """
        transfer = self._transfer(uploads, transport, inputs_mode, options)
        if transfer is not None:
            options["inputs"] = list(options.get("inputs") or []) + transfer.inputs
        if legacy_command is not None:
            if image is not None or runtime is not None:
                raise ValueError("run(image, command) takes no runtime= or image=")
            if not isinstance(command, str):
                raise TypeError("run(image, command): image must be a string")
            image, command = command, legacy_command
        key = check_idempotency_key(idempotency_key) if idempotency_key is not None else new_idempotency_key()
        if parts is not None or any(k in options for k in SPLIT_OPTIONS):
            warnings.warn(SPLIT_CHOICE_GONE, DeprecationWarning, stacklevel=2)
            for k in SPLIT_OPTIONS:
                options.pop(k, None)
        reads_parts = _reads_parts(command, sources)

        def split(body: Dict[str, Any]) -> Dict[str, Any]:
            return mark_parts(body, reads_parts)
        accelerator = self._gpu_mode(gpu_enabled, emulate_gpu, gpu, options)
        packages = _resolve_packages(packages, command, sources, runtime, image, accelerator or gpu)
        libs = _cuda_libs.detect(command, sources, packages)
        if resources is not None:
            if resources != "auto":
                raise ValueError("resources must be 'auto' (or left out to size the job yourself)")
            plan = self.plan(command, runtime=runtime, image=image, packages=packages, gpu=gpu, sources=sources,
                             data_bytes=data_bytes, _mode=accelerator, **options)
            self._confirm_estimate(plan, on_estimate)
            body = split(dict(plan.submit["body"]))
            if body.get("class") not in GPU_CLASSES:
                if accelerator == "cpu" or _auto.REASON_CUDA_FALLBACK in plan.reasons:
                    _refuse_cpu(libs)
                return self._submit(body, key=key, relay=transfer)
            prepared = self._with_packages(body, plan.submit.get("packages"), libs, image)
            if accelerator == "auto":
                def cpu_body() -> Dict[str, Any]:
                    _refuse_cpu(libs)
                    return dict(self.plan(command, runtime=runtime, image=image, packages=packages, gpu=gpu,
                                          sources=sources, data_bytes=data_bytes, _mode="cpu",
                                          **options).submit["body"])
                return self._submit_or_fall_back(prepared, cpu_body, key, relay=transfer)
            return self._submit(*prepared, key=key, relay=transfer)
        if data_bytes or on_estimate is not None:
            raise ValueError("data_bytes= and on_estimate= go with resources='auto'")

        def body_for(acc: Optional[str], info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            opts = dict(options)
            if acc == "cpu":
                _refuse_cpu(libs)
                opts = _fallback_size(opts, info if info is not None else self.job_size())
            kw = dict(runtime=runtime, image=image, gpu=True if acc == "gpu" and not gpu else gpu,
                      emulate_gpu=acc == "cpu", **opts)
            # A GPU job gets its packages from a setup job (it has no network).
            image_ref, argv, body = self.prepare(command, packages=None, **kw)
            if body.get("class") not in GPU_CLASSES and packages:
                image_ref, argv, body = self.prepare(command, packages=packages, **kw)
            body.update(image=image_ref, command=argv)
            return split(body)

        def ready(acc: Optional[str]) -> Tuple[Dict[str, Any], str]:
            body = body_for(acc)
            if body.get("class") in GPU_CLASSES:
                return self._with_packages(body, packages, libs, image)
            return body, ""

        if accelerator == "auto":
            info = self.job_size()
            if _gpu_possible(info, None, runtime, image, options):
                return self._submit_or_fall_back(ready("gpu"), lambda: body_for("cpu", info), key, relay=transfer)
            return self._submit(body_for("cpu", info), key=key, relay=transfer,
                                fallback="no GPU fits this job" + _why_no_gpu(info, None))
        return self._submit(*ready(accelerator), key=key, relay=transfer)

    def _gpu_mode(self, gpu_enabled: Optional[bool], emulate_gpu: bool, gpu: Any,
                  options: Dict[str, Any]) -> Optional[str]:
        return gpu_mode(self.gpu_enabled, gpu_enabled, emulate_gpu, gpu, options)

    def submit(self, body: Dict[str, Any], *, idempotency_key: Optional[str] = None,
               uploads: Union[Mapping[str, str], Iterable[Tuple[str, str]], None] = None,
               transport: str = "store", inputs_mode: Optional[str] = None) -> Job:
        """Send a POST /v1/jobs body as is, such as one from `prepare` (with
        image and command added) or `plan(...).submit["body"]`. The idempotency
        key works as in `run`, and `uploads`, `transport` and `inputs_mode`
        too: the uploads' inputs are added to the body's."""
        key = check_idempotency_key(idempotency_key) if idempotency_key is not None else new_idempotency_key()
        body = dict(body)
        transfer = self._transfer(uploads, transport, inputs_mode, body)
        if transfer is not None:
            body["inputs"] = list(body.get("inputs") or []) + transfer.inputs
        return self._submit(body, key=key, relay=transfer)

    def _transfer(self, uploads: Union[Mapping[str, str], Iterable[Tuple[str, str]], None], transport: str,
                  inputs_mode: Optional[str], options: Mapping[str, Any]) -> Optional["_relay.Transfer"]:
        """How `uploads` reach the job (see `run`): checked and hashed now, and
        for relay or auto, the relay list fetched, verified and ranked."""
        if transport not in _relay.TRANSPORTS:
            raise ValueError("transport must be 'store', 'relay' or 'auto'")
        if inputs_mode is not None:
            if transport == _relay.TRANSPORT_STORE:
                raise ValueError("inputs_mode goes only with transport='relay' or 'auto'")
            if inputs_mode not in (_relay.INPUTS_DURABLE, _relay.INPUTS_DIRECT):
                raise ValueError("inputs_mode must be 'durable' or 'direct'")
        for k in ("transport", "inputs_mode", "relay_client_key"):
            if k in options:
                raise ValueError(f"{k} is set by run(transport=...); do not pass it as a job field")
        if not uploads:
            if transport == _relay.TRANSPORT_RELAY:
                raise ValueError("transport='relay' streams uploads=; this run has none")
            return None
        files = _relay.uploads_of(uploads)
        project = str(options.get("project_id") or self.default_project_id())
        t = _relay.Transfer(transport, inputs_mode or _relay.INPUTS_DURABLE, files, project)
        try:
            t.plan(self, stored_inputs=bool(options.get("inputs")))
        except _relay.RelayError as e:
            raise PogoroError(0, "relay", str(e)) from None
        return t

    def _submit(self, body: Dict[str, Any], setup_job: str = "", *, key: str = "", fallback: str = "",
                relay: Optional["_relay.Transfer"] = None) -> Job:
        if relay is not None:
            try:
                body = relay.attach(self, body)
            except _relay.RelayError as e:
                raise PogoroError(0, "relay", str(e)) from None
        data, headers = self._exchange("POST", "/jobs", body, idempotency_key=key or new_idempotency_key())
        job = Job.from_api(data)
        replayed = str((headers or {}).get(REPLAYED_HEADER) or "").strip().lower() == "true"
        if fallback or replayed or setup_job:
            job = dataclasses.replace(job, fallback=fallback, replayed=replayed, setup_job=setup_job)
        if relay is not None:
            job = relay.deliver(self, job)
        return job

    def _submit_or_fall_back(self, gpu: Tuple[Dict[str, Any], str], cpu_body: Callable[[], Dict[str, Any]],
                             key: str = "", relay: Optional["_relay.Transfer"] = None) -> Job:
        """Submit a GPU job (body, setup job id); if the coordinator refuses it
        for a GPU reason (no GPU hosts, account not verified for GPUs), cancel
        its setup job and submit the CPU fallback instead. A refused submit
        started nothing, so this never runs a job twice. The CPU job is a
        different body, so it gets its own idempotency key."""
        key = key or new_idempotency_key()
        try:
            return self._submit(*gpu, key=key, relay=relay)
        except PogoroError as e:
            if not _gpu_refused(e):
                raise
            if gpu[1]:
                self._cancel_quietly(gpu[1])
            try:
                body = cpu_body()
            except PogoroError as r:
                if r.code != "gpu_required":
                    raise
                raise PogoroError(0, r.code, f"the GPU job was refused ({e.message}), and {r.message}",
                                  r.details) from None
            return self._submit(body, key=fallback_idempotency_key(key), relay=relay,
                                fallback=f"the GPU job was refused ({e.message})")

    def _with_packages(self, body: Dict[str, Any], packages: Optional[Sequence[str]],
                       libs: Sequence["_cuda_libs.Library"], image: Optional[str]) -> Tuple[Dict[str, Any], str]:
        """A GPU job's body with its packages ready, and the id of the setup job
        that installs them ("" when they were installed before, or none are
        needed). See pogoro.gpu_setup."""
        ps = _gpu_setup.package_set(body["image"], packages, libs, known_image=image is None, arch=body.get("arch"))
        if ps is None:
            return body, ""
        if body["image"] == RUNTIMES["cuda"].image:
            raise ValueError("the cuda runtime has no Python, so it cannot take packages ("
                             + ", ".join(ps.packages) + "); use runtime='pytorch' or your own image")
        project = str(body.get("project_id") or self.default_project_id())
        setup = ""
        if not self._artifacts_ready(project, ps.artifacts):
            setup = self._submit(_gpu_setup.setup_job(ps, project)).id
        return _gpu_setup.add_packages(body, ps, project, setup or None), setup

    def _artifacts_ready(self, project_id: str, names: Sequence[str]) -> bool:
        """Whether every named artifact exists in the project and its file was
        written (a job's output is listed from the moment the job starts)."""
        found = {}
        for a in (self._request("GET", "/artifacts") or {}).get("artifacts") or []:
            if a.get("version", "v1") == "v1" and str(a.get("project_id", project_id)) == str(project_id):
                found[a.get("name")] = str(a.get("id"))
        if not all(n in found for n in names):
            return False
        for n in names:
            try:
                url = self._request("GET", f"/artifacts/{found[n]}/get")["url"]
                req = urllib.request.Request(url, method="GET", headers={"Range": "bytes=0-0"})
                self._raw(req)
            except PogoroError as e:
                if e.status != 416:  # 416: an empty file, which exists
                    return False
            except (KeyError, TypeError):
                return False
        return True

    def _setup_output(self, job: Job, result: Result) -> Result:
        """A failed GPU job whose setup job failed: the setup job's output first,
        since that is where the reason is."""
        if not job.setup_job or result.ok:
            return result
        try:
            setup = self.get(job.setup_job)
            if setup.succeeded:
                return result
            text = self.output(job.setup_job)
        except PogoroError:
            return result
        out = f"pogoro: the setup job {job.setup_job} that installs this job's packages {setup.status}:\n{text}\n"
        return Result(job=dataclasses.replace(result.job, setup_job=job.setup_job), output=out + result.output,
                      truncated=result.truncated)

    def prepare(self, command: Union[str, Sequence[str]], *, runtime: Optional[str] = None,
                image: Optional[str] = None, packages: Optional[Sequence[str]] = None,
                gpu: Union[bool, str, None] = None, default_runtime: str = "python",
                emulate_gpu: bool = False,
                **options: Any) -> Tuple[str, List[str], Dict[str, Any]]:
        """(image, command, other fields) for a submit, without sending it. Useful to check
        what `run` would send."""
        opts = dict(options)
        if "job_class" in opts:
            jc = opts.pop("job_class")
            if jc is not None:
                opts["class"] = jc
        if opts.get("after") is not None:
            opts["after"] = [getattr(j, "id", j) for j in opts["after"]]
        opts = {k: v for k, v in opts.items() if v is not None}
        packages = _resolve_packages(packages, command, None, runtime, image, gpu or emulate_gpu)
        return build_job(command, runtime=runtime, image=image, packages=packages, gpu=gpu,
                         default_runtime=default_runtime, options=opts, emulate_gpu=emulate_gpu)

    def job_size(self) -> Dict[str, Any]:
        """The coordinator's public size bounds and prices (GET /v1/job-size), with the
        GPU class prices while GPU jobs are accepted."""
        return self._request("GET", "/job-size") or {}

    def plan(self, command: Union[str, Sequence[str]], *, runtime: Optional[str] = None,
             image: Optional[str] = None, packages: Optional[Sequence[str]] = None,
             gpu: Union[bool, str, None] = None, sources: Optional[Dict[str, str]] = None,
             data_bytes: int = 0, default_runtime: str = "python", job_size: Optional[Dict[str, Any]] = None,
             gpu_enabled: Optional[bool] = None, emulate_gpu: bool = False, _mode: Any = "",
             **options: Any) -> "_auto.AutoPlan":
        """The Auto pick for a job and its estimated price, without sending the job.

        Only what you left unset is picked: a runtime or image, gpu or job_class,
        cpu or ram_mb you pass is kept. `plan.submit["body"]` is what
        `run(..., resources="auto")` sends. Reads the public GET /v1/job-size
        unless you pass its answer as `job_size`."""
        info = job_size if job_size is not None else self.job_size()
        packages = _resolve_packages(packages, command, sources, runtime, image, gpu or gpu_enabled or emulate_gpu)
        return auto_plan(info, command, runtime=runtime, image=image, packages=packages, gpu=gpu,
                         sources=sources, data_bytes=data_bytes, default_runtime=default_runtime,
                         prepare=self.prepare,
                         accelerator=self._gpu_mode(gpu_enabled, emulate_gpu, gpu, options) if _mode == "" else _mode,
                         **options)

    @staticmethod
    def _confirm_estimate(plan: "_auto.AutoPlan", on_estimate: Optional[Callable[["_auto.AutoPlan"], Any]]) -> None:
        hook = on_estimate if on_estimate is not None else _auto.print_estimate
        if hook(plan) is False:
            raise PogoroError(0, "estimate_declined", "on_estimate returned False; the job was not submitted",
                              {"plan": plan.describe()})

    def invoke(self, command: Union[str, Sequence[str]], *, timeout: float = 600.0,
               max_cost_usd: Optional[float] = None, max_output_bytes: int = 1 << 20,
               on_log: Optional[Callable[[str], Any]] = None, **run_options: Any) -> Result:
        """Run a command, wait for it, and return its output: one call, like invoking a function.

            r = client.invoke("python -c 'print(6*7)'")
            print(r.output, r.exit_code, r.cost_usd)

        The job is cancelled if the wait times out, is interrupted, or the cost passes
        `max_cost_usd` (checked at each poll, so it can go over by one poll's worth).
        `on_log(text)` is called with each log chunk as it arrives. Only the last
        `max_output_bytes` of output are kept. A failed job is returned, not raised;
        call `.raise_for_status()` to raise.
        """
        job = self.run(command, **run_options)
        return self._setup_output(job, self.follow(job.id, timeout=timeout, max_cost_usd=max_cost_usd,
                                                   max_output_bytes=max_output_bytes, on_log=on_log))

    def follow(self, job_id: str, *, timeout: float = 600.0, max_cost_usd: Optional[float] = None,
               max_output_bytes: int = 1 << 20, on_log: Optional[Callable[[str], Any]] = None,
               cancel_on_exit: bool = True) -> Result:
        """Wait for a submitted job while reading its logs; see `invoke`."""
        limit = None if max_cost_usd is None else int(round(max_cost_usd * 1_000_000))
        out: List[str] = []
        size = 0
        truncated = False
        seq = 0

        def drain() -> None:
            # Logs are best effort: a failed log read must never cancel or fail the job.
            try:
                _drain()
            except PogoroError:
                pass

        def _drain() -> None:
            nonlocal seq, size, truncated
            for chunk in self.logs(job_id, after_seq=seq):
                seq = max(seq, chunk.seq)
                if on_log is not None:
                    on_log(chunk.text)
                out.append(chunk.text)
                size += len(chunk.text.encode("utf-8", "replace"))
                while size > max_output_bytes and len(out) > 1:
                    size -= len(out.pop(0).encode("utf-8", "replace"))
                    truncated = True

        try:
            job = self.wait(job_id, timeout=timeout, max_cost_micros=limit, on_poll=lambda _j: drain())
        except BudgetExceeded:
            raise  # wait() already cancelled it
        except BaseException:
            if cancel_on_exit:
                self._cancel_quietly(job_id)
            raise
        drain()  # the last lines can land after the final status
        text = "".join(out)
        if len(text.encode("utf-8", "replace")) > max_output_bytes:
            text = text.encode("utf-8", "replace")[-max_output_bytes:].decode("utf-8", "ignore")
            truncated = True
        return Result(job=job, output=text, truncated=truncated)

    def run_many(self, commands: Iterable[Any], *, parallel: int = 4, timeout: float = 3600.0,
                 max_cost_usd: Optional[float] = None, keep_going: bool = False,
                 on_done: Optional[Callable[[int, Result], Any]] = None, ordered: bool = True,
                 progress: Optional[bool] = None, **run_options: Any) -> List[Any]:
        """Run many jobs, `parallel` at a time, and return their Results in the
        order given.

            results = client.run_many([f"python score.py --part {i}" for i in range(20)],
                                      parallel=10, gpu_enabled=True, max_cost_usd=5)

        Each item is a command, or a dict with "command" and settings that apply
        to that item only (over `run_options`, which are `invoke`'s). `timeout` is
        per job. `max_cost_usd` caps the total: once the jobs that finished cost
        more, nothing more starts, the running ones are cancelled and
        `BudgetExceeded` is raised. A job refused because the API key is at its
        limit of jobs at once is submitted again when one finishes, so
        `parallel` may be set higher than that limit. A failed job is a Result
        like any other; an error (a refused submit, a timeout) is raised after the
        others are cancelled, or, with `keep_going=True`, put in its place while
        the rest run. `on_done(index, result)` is called as each one ends.
        An item dict may carry its own `idempotency_key`; an item submitted
        again after a key limit keeps it.

        `ordered=False` returns the results in the order the jobs finished
        instead; `result.index` is each one's place in `commands`. `progress=True`
        shows how many have finished (a tqdm bar when tqdm is installed, else
        one line on stderr); by default it is shown in Jupyter only."""
        many = _Many(self, commands, parallel=parallel, timeout=timeout, max_cost_usd=max_cost_usd,
                     keep_going=keep_going, on_done=on_done, progress=progress, run_options=run_options)
        results: List[Any] = [None] * len(many.items) if ordered else []
        try:
            for i, value in many:
                if ordered:
                    results[i] = value
                else:
                    results.append(value)
        finally:
            many.close()
        return results

    def run_each(self, commands: Iterable[Any], *, parallel: int = 4, timeout: float = 3600.0,
                 max_cost_usd: Optional[float] = None, keep_going: bool = False,
                 on_done: Optional[Callable[[int, Result], Any]] = None, progress: Optional[bool] = None,
                 **run_options: Any) -> Iterator[Any]:
        """Like `run_many`, but yield each Result as soon as its job ends, in the
        order they finish (like `asyncio.as_completed`).

            for r in client.run_each(commands, parallel=10):
                print(r.index, r.ok, r.output)

        `result.index` is the item's place in `commands`. Jobs start when you
        start iterating. Leaving the loop early (break, an exception, closing
        the generator) cancels the jobs still running and starts no more."""
        many = _Many(self, commands, parallel=parallel, timeout=timeout, max_cost_usd=max_cost_usd,
                     keep_going=keep_going, on_done=on_done, progress=progress, run_options=run_options)

        def each() -> Iterator[Any]:
            try:
                for _, value in many:
                    yield value
            finally:
                many.close()
        return each()

    def _cancel_quietly(self, job_id: str) -> None:
        # The job may have finished in the meantime; a refused cancel is fine.
        try:
            self.cancel(job_id)
        except PogoroError:
            pass

    def get(self, job_id: str) -> Job:
        return Job.from_api(self._request("GET", f"/jobs/{job_id}"))

    def cancel(self, job_id: str) -> None:
        self._request("POST", f"/jobs/{job_id}/cancel")

    def list(self, *, limit: int = 50) -> List[Job]:
        """The newest `limit` jobs. The API has no cursor for /jobs."""
        data = self._request("GET", "/jobs", query={"limit": limit})
        return [Job.from_api(j) for j in data.get("jobs") or []]

    def wait(self, job_id: str, *, timeout: float = 600.0, poll: float = 1.0, backoff: float = 1.5,
             max_poll: float = 15.0, max_cost_micros: Optional[int] = None,
             on_poll: Optional[Callable[[Job], Any]] = None) -> Job:
        """Poll until the job is terminal. The poll interval grows by `backoff` up to `max_poll`.

        With `max_cost_micros`, a job whose cost passes it is cancelled and
        BudgetExceeded is raised. `on_poll(job)` is called after each read.
        """
        deadline = time.monotonic() + timeout
        while True:
            job = self.get(job_id)
            if on_poll is not None:
                on_poll(job)
            if job.done:
                return job
            if max_cost_micros is not None and job.cost_micros > max_cost_micros:
                self._cancel_quietly(job_id)
                raise BudgetExceeded(job, max_cost_micros)
            if time.monotonic() >= deadline:
                raise WaitTimeout(job_id, job.status)
            self._sleep(min(poll, max(0.0, deadline - time.monotonic())))
            poll = min(max_poll, poll * backoff)

    def logs(self, job_id: str, *, after_seq: int = 0, limit: int = 500,
             part: Optional[int] = None) -> Iterator[LogChunk]:
        """Yield every stored log chunk after `after_seq`, following pages. For a
        job that ran as parts every part's lines come merged, each prefixed
        "[part N] "; `part=N` reads that part alone."""
        query: Dict[str, Any] = {"after_seq": after_seq, "limit": limit}
        while True:
            query["after_seq"] = after_seq
            if part is not None:
                query["part"] = int(part)
            page = LogPage.from_api(self._request("GET", f"/jobs/{job_id}/logs", query=query))
            if not page.chunks:
                return
            for chunk in page.chunks:
                yield chunk
            after_seq = max(page.next_seq, page.chunks[-1].seq)

    def output(self, job_id: str) -> str:
        """Every stored log line of a job, as one string."""
        return "".join(c.text for c in self.logs(job_id))

    # -- account and costs ---------------------------------------------------
    def whoami(self) -> Dict[str, Any]:
        """Who this token is (GET /v1/whoami): kind, account, scopes. A quick way
        to check that the API key works."""
        return self._request("GET", "/whoami") or {}

    def key_usage(self) -> Dict[str, Any]:
        """This API key's limits and what it has used (the `key` part of whoami):
        monthly_spend_limit_micros, daily_job_limit, concurrent_job_limit,
        expires_at and `usage` (spend_this_month_micros, jobs_today, jobs_running,
        day_resets_at, month_resets_at). {} when signed in as a person, or when
        the coordinator does not report key limits."""
        return dict((self.whoami() or {}).get("key") or {})

    # -- API keys (needs a person's sign-in or an account:admin key) -----------
    def list_keys(self) -> List[Dict[str, Any]]:
        return list((self._request("GET", "/keys") or {}).get("keys") or [])

    def create_key(self, name: str, *, scopes: Optional[Sequence[str]] = None,
                   monthly_spend_limit_usd: Optional[float] = None, daily_job_limit: Optional[int] = None,
                   concurrent_job_limit: Optional[int] = None, expires_at: Optional[str] = None) -> Dict[str, Any]:
        """Create an API key. The answer holds the secret once, in `token`; it
        cannot be read again. `scopes` default to DEFAULT_KEY_SCOPES (run jobs,
        artifacts and secrets; no account:admin)."""
        body: Dict[str, Any] = {"name": name, "scopes": list(DEFAULT_KEY_SCOPES if scopes is None else scopes)}
        body.update(_key_limits(monthly_spend_limit_usd, daily_job_limit, concurrent_job_limit, expires_at))
        return self._request("POST", "/keys", body) or {}

    def update_key(self, key_id: str, *, name: Optional[str] = None, monthly_spend_limit_usd: Optional[float] = None,
                   daily_job_limit: Optional[int] = None, concurrent_job_limit: Optional[int] = None,
                   expires_at: Optional[str] = None) -> Dict[str, Any]:
        """Change a key's name or limits. Left out: unchanged. 0 (or "" for
        expires_at) removes that limit."""
        body = _key_limits(monthly_spend_limit_usd, daily_job_limit, concurrent_job_limit, expires_at)
        if name is not None:
            body["name"] = name
        return self._request("PATCH", f"/keys/{urllib.parse.quote(key_id)}", body) or {}

    def delete_key(self, key_id: str) -> None:
        """Revoke a key at once; requests that use it then get 401."""
        self._request("DELETE", f"/keys/{urllib.parse.quote(key_id)}")

    def billing(self) -> Dict[str, Any]:
        """Your account's billing summary in USD micros: plan, balance, usage this month
        (GET /v1/billing). A person's sign-in only; API keys get 403."""
        return self._request("GET", "/billing") or {}

    def spend(self, *, limit: int = 50) -> Dict[str, Any]:
        """Cost of the newest `limit` jobs, from the job list (works with an API key).
        Returns {"total_micros", "total_usd", "jobs": [{"id", "status", "cost_micros"}]}."""
        jobs = self.list(limit=limit)
        total = sum(j.cost_micros for j in jobs)
        return {"total_micros": total, "total_usd": total / 1_000_000,
                "jobs": [{"id": j.id, "status": j.status, "cost_micros": j.cost_micros} for j in jobs]}

    def host_stats(self) -> Dict[str, Any]:
        """Read-only stats for the caller's own hosting nodes (GET /v1/host/stats).

        Needs a person's token or machine token; API keys are refused (403).
        """
        return self._request("GET", "/host/stats") or {}

    # -- schedules (coordinator cron) --------------------------------------
    def create_schedule(self, name: str, cron: str, job: Dict[str, Any], *, enabled: bool = True) -> Dict[str, Any]:
        """Submit `job` (a POST /v1/jobs body) each time the five-field UTC `cron` matches."""
        out: Dict[str, Any] = self._request("POST", "/schedules", {"name": name, "cron": cron, "job": job, "enabled": enabled})
        return out

    def list_schedules(self) -> List[Dict[str, Any]]:
        return list((self._request("GET", "/schedules") or {}).get("schedules") or [])

    def get_schedule(self, schedule_id: str) -> Dict[str, Any]:
        out: Dict[str, Any] = self._request("GET", f"/schedules/{urllib.parse.quote(schedule_id)}")
        return out

    def update_schedule(self, schedule_id: str, *, name: Optional[str] = None, cron: Optional[str] = None,
                        job: Optional[Dict[str, Any]] = None, enabled: Optional[bool] = None) -> Dict[str, Any]:
        """Change only the fields given; the rest keep their value."""
        body = {k: v for k, v in (("name", name), ("cron", cron), ("job", job), ("enabled", enabled)) if v is not None}
        out: Dict[str, Any] = self._request("PATCH", f"/schedules/{urllib.parse.quote(schedule_id)}", body)
        return out

    def delete_schedule(self, schedule_id: str) -> None:
        self._request("DELETE", f"/schedules/{urllib.parse.quote(schedule_id)}")

    # -- projects, artifacts and secrets (used by pogoro.remote) --------
    def default_project_id(self) -> str:
        """Your account's project named "default", else its first project (as the CLI's `artifact` command does)."""
        projects = (self._request("GET", "/projects") or {}).get("projects") or []
        for p in projects:
            if p.get("name") == "default":
                return str(p["id"])
        if projects:
            return str(projects[0]["id"])
        raise PogoroError(0, "no_project", "no project found; your account should have a default project")

    def upload_artifact(self, project_id: str, name: str, data: bytes, *, version: str = "v1") -> str:
        """Create name@version, upload `data` (one PUT to its presigned URL, or in
        parts when the coordinator advertises `multipart_above_bytes` and `data`
        is larger), complete it, and return its id. Pass the same bytes to
        `pogoro.uploads.job_input` for the job's `inputs[]` entry."""
        view = memoryview(data)
        return self._upload(project_id, name, version, _ViewReader(view), len(view),
                            hashlib.sha256(view).hexdigest())

    def upload_file(self, project_id: str, name: str, path: Union[str, "os.PathLike[str]"], *,
                    version: str = "v1") -> str:
        """`upload_artifact` for a local file, read as it is sent (one part in
        memory at a time when it goes in parts) instead of loaded whole."""
        h = hashlib.sha256()
        size = 0
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
                size += len(block)
        with open(path, "rb") as f:
            return self._upload(project_id, name, version, f, size, h.hexdigest())

    def _upload(self, project_id: str, name: str, version: str, body: Any, size: int, hexdigest: str) -> str:
        return self._send_artifact(self._create_artifact(project_id, name, version), body, size, hexdigest)

    def _create_artifact(self, project_id: str, name: str, version: str) -> Dict[str, Any]:
        created: Dict[str, Any] = self._request("POST", "/artifacts",
                                                {"project_id": project_id, "name": name, "version": version})
        return created

    def _send_artifact(self, created: Dict[str, Any], body: Any, size: int, hexdigest: str) -> str:
        """Upload the bytes of an artifact made by `_create_artifact` and complete it."""
        art = str(created["id"])
        if _uploads.multipart_wanted(created.get("multipart_above_bytes"), size):
            def sign(req: Dict[str, Any]) -> Dict[str, Any]:
                return self._request("POST", f"/artifacts/{art}/multipart", req) or {}
            try:
                _uploads.upload_parts(sign, self._put_part, body, size)
            except _uploads.UploadError as e:
                raise PogoroError(0, "storage", str(e)) from None
        else:
            req = urllib.request.Request(created["put_url"], data=body, method="PUT")
            for k, v in (created.get("headers") or {}).items():
                req.add_header(k, v)
            if not req.has_header("Content-length"):
                req.add_header("Content-Length", str(size))
            self._raw(req)
        self._request("POST", f"/artifacts/{art}/complete", {"digest": "sha256:" + hexdigest, "size_bytes": size})
        return art

    def _put_part(self, url: str, headers: Mapping[str, str], part: bytes) -> str:
        """PUT one part with exactly the signed headers; return its ETag. Errors
        never carry the URL, which holds a signature."""
        try:
            req = urllib.request.Request(url, data=part, method="PUT")
            for k, v in headers.items():
                req.add_header(k, v)
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp.read(1 << 20)
                etag = resp.headers.get("ETag") or ""
        except urllib.error.HTTPError as e:
            e.close()
            raise _uploads.UploadError(f"PUT status {e.code}") from None
        except (urllib.error.URLError, ValueError) as e:
            reason = getattr(e, "reason", None)
            raise _uploads.UploadError(f"PUT failed: {reason}" if isinstance(e, urllib.error.URLError)
                                       else "the part URL is not valid") from None
        except (ConnectionError, TimeoutError, OSError) as e:
            raise _uploads.UploadError(f"PUT failed: {type(e).__name__}") from None
        if not etag:
            raise _uploads.UploadError("PUT answered no ETag")
        return etag

    def find_artifact(self, project_id: str, name: str, *, version: str = "v1") -> Optional[str]:
        """The id of name@version in `project_id`, or None."""
        for a in (self._request("GET", "/artifacts") or {}).get("artifacts") or []:
            if a.get("name") == name and a.get("version", "v1") == version and \
                    str(a.get("project_id", project_id)) == str(project_id):
                return str(a["id"])
        return None

    def download_artifact(self, artifact_id: str) -> bytes:
        """The bytes of an artifact, fetched through its presigned GET URL."""
        url = self._request("GET", f"/artifacts/{artifact_id}/get")["url"]
        return self._raw(urllib.request.Request(url, method="GET"))

    def put_secret(self, project_id: str, name: str, value: str) -> None:
        self._request("PUT", f"/projects/{project_id}/secrets/{urllib.parse.quote(name)}", {"value": value})

    def delete_secret(self, project_id: str, name: str) -> None:
        self._request("DELETE", f"/projects/{project_id}/secrets/{urllib.parse.quote(name)}")

    def _raw(self, req: urllib.request.Request) -> bytes:
        # Presigned URLs carry their own authorization: never send the API token there.
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw: bytes = resp.read()
                return raw
        except urllib.error.HTTPError as e:
            body = e.read(); e.close()
            raise PogoroError(e.code, "storage", body[:200].decode("utf-8", "replace")) from None
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise PogoroError(0, "connection", str(e)) from None


class _ViewReader:
    """A file-like reader over bytes already in memory, so upload_artifact and
    upload_file share one path without copying `data` whole."""

    def __init__(self, view: memoryview):
        self._view, self._pos = view, 0

    def read(self, n: int = -1) -> bytes:
        end = len(self._view) if n is None or n < 0 else min(len(self._view), self._pos + n)
        out = self._view[self._pos:end].tobytes()
        self._pos = end
        return out


# Markers in _Many's queue: an item that did not run, and close() waking the reader.
_SKIPPED = object()
_WAKE = object()


class _Closed(Exception):
    """_Many.stop after close(): the caller stopped reading; nothing to raise."""


class _Many:
    """The jobs of one run_many or run_each call: `parallel` worker threads run
    them and put each outcome on a queue as it ends; iterating yields
    (index, Result or error) in that order."""

    def __init__(self, client: "Client", commands: Iterable[Any], *, parallel: int, timeout: float,
                 max_cost_usd: Optional[float], keep_going: bool, on_done: Optional[Callable[[int, Result], Any]],
                 progress: Optional[bool], run_options: Dict[str, Any]):
        self.items = list(commands)
        if parallel < 1:
            raise ValueError("parallel must be at least 1")
        if run_options.get("idempotency_key") is not None and len(self.items) > 1:
            raise ValueError("idempotency_key names one job: give each item its own in its dict")
        self.client = client
        self.parallel = parallel
        self.timeout = timeout
        self.limit = None if max_cost_usd is None else int(round(max_cost_usd * 1_000_000))
        self.keep_going = keep_going
        self.on_done = on_done
        self.progress = progress
        self.run_options = run_options
        self.lock = threading.Lock()
        self.outcomes: "queue.Queue[Any]" = queue.Queue()
        self.spent = 0
        self.stop: Optional[BaseException] = None
        self.live: Dict[str, bool] = {}
        self.pool: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def __iter__(self) -> Iterator[Tuple[int, Any]]:
        total = len(self.items)
        if total == 0:
            return
        from ._progress import Progress
        bar = Progress(total, self.progress)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(self.parallel, total),
                                                          thread_name_prefix="pogoro-run")
        for i in range(total):
            self.pool.submit(self._guarded, i)
        try:
            for _ in range(total):
                got = self.outcomes.get()
                if got is _WAKE:
                    return
                i, value = got
                if value is not _SKIPPED:
                    bar.update(value)
                with self.lock:
                    stopping = self.stop is not None
                if not stopping and value is not _SKIPPED:
                    yield i, value
            with self.lock:
                stop = self.stop
            if stop is not None and not isinstance(stop, _Closed):
                raise stop
        finally:
            bar.close()

    def close(self) -> None:
        """Stop: start nothing more and cancel the jobs still running."""
        with self.lock:
            if self.stop is None:
                self.stop = _Closed()
            ids = list(self.live)
        for job_id in ids:
            self.client._cancel_quietly(job_id)
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
        self.outcomes.put(_WAKE)

    def _one(self, i: int) -> Any:
        client = self.client
        item = self.items[i]
        opts = dict(self.run_options)
        if isinstance(item, dict):
            item = dict(item)
            cmd = item.pop("command")
            opts.update(item)
        else:
            cmd = item
        per_job_limit = opts.pop("max_cost_usd", None)
        # One key for every try of this item: a refused submit is not stored,
        # so trying it again with the same key is a new submit.
        if opts.get("idempotency_key") is None:
            opts["idempotency_key"] = new_idempotency_key()
        delay = 1.0
        while True:
            with self.lock:
                if self.stop is not None:
                    return _SKIPPED
            try:
                job = client.run(cmd, **opts)
                break
            except KeyLimitExceeded as e:
                if e.limit != "concurrent_jobs":
                    raise
                client._sleep(delay)  # a slot frees when one of ours ends
                delay = min(delay * 2, 30.0)
        with self.lock:
            self.live[job.id] = True
            stopping = self.stop is not None
        try:
            if stopping:  # stopped while this one was being submitted
                client._cancel_quietly(job.id)
                return _SKIPPED
            r = client.follow(job.id, timeout=self.timeout, max_cost_usd=per_job_limit)
        finally:
            with self.lock:
                self.live.pop(job.id, None)
        if job.fallback:
            r = dataclasses.replace(r, job=dataclasses.replace(r.job, fallback=job.fallback))
        r = dataclasses.replace(client._setup_output(job, r), index=i)
        if self.on_done is not None:
            self.on_done(i, r)
        with self.lock:
            self.spent += r.cost_micros
            if self.limit is not None and self.spent > self.limit and self.stop is None:
                self.stop = BudgetExceeded(r.job, self.limit)
        return r

    def _guarded(self, i: int) -> None:
        value: Any = _SKIPPED
        try:
            value = self._one(i)
        except BaseException as e:  # noqa: BLE001 - reported to the caller by __iter__
            if self.keep_going and not isinstance(e, (KeyboardInterrupt, SystemExit)):
                value = e
            else:
                with self.lock:
                    if self.stop is None:
                        self.stop = e
        finally:
            with self.lock:
                ids = list(self.live) if self.stop is not None else []
            for job_id in ids:
                self.client._cancel_quietly(job_id)
            self.outcomes.put((i, value))


def auto_plan(info: Dict[str, Any], command: Union[str, Sequence[str]], *, runtime: Optional[str] = None,
              image: Optional[str] = None, packages: Optional[Sequence[str]] = None,
              gpu: Union[bool, str, None] = None, sources: Optional[Dict[str, str]] = None, data_bytes: int = 0,
              default_runtime: str = "python", prepare: Optional[Callable[..., Any]] = None,
              accelerator: Optional[str] = None,
              **options: Any) -> "_auto.AutoPlan":
    """Apply the Auto rules to a job and price the result. `prepare` turns the
    final settings into (image, argv, body) the way `Client.prepare` does.

    With `accelerator` "cpu" (emulate_gpu), or "auto" (gpu_enabled) when the
    code uses CUDA but no GPU fits, the job runs on CPUs with the CUDA fallback
    (reason `cuda_fallback`)."""
    if accelerator == "gpu" and gpu in (None, False) and options.get("job_class") is None and options.get("class") is None:
        gpu, accelerator = True, None
    if isinstance(command, str):
        line = command
    else:
        line = " ".join(str(a) for a in command)
    pkgs = list(packages or [])
    explicit_class = options.get("job_class") if options.get("job_class") is not None else options.get("class")
    explicit_size = options.get("cpu") is not None or options.get("ram_mb") is not None
    network = options.get("network")
    installs = bool(pkgs) or network not in (None, "none")
    if runtime is not None and runtime in RUNTIMES and RUNTIMES[runtime].packages:
        installs = True
    sizing_fixed = gpu not in (None, False) or explicit_class is not None
    # A size you typed means CPUs: Auto then never turns the job into a GPU job.
    gpu_classes = [] if (sizing_fixed or explicit_size or accelerator == "cpu") else list(info.get("gpu_classes") or [])
    plan = _auto.infer(line, texts=dict(sources or {}), packages=pkgs, installs=installs, data_bytes=data_bytes,
                       default_runtime=default_runtime, bounds=info, gpu_classes=gpu_classes)
    if explicit_size or sizing_fixed:
        plan.problems = [p for p in plan.problems if p != _auto.PROBLEM_GPU_UNPRICED]

    cuda_left = [p for p in plan.problems if p in (_auto.PROBLEM_GPU_NEEDS_NETWORK, _auto.PROBLEM_GPU_UNPRICED)]
    fallback = (accelerator == "cpu" and not sizing_fixed) or (accelerator == "auto" and not plan.job_class and bool(cuda_left))
    run_accel = None
    if fallback:
        run_accel = "cpu"
        plan.problems = [p for p in plan.problems if p not in cuda_left]
        plan.reasons.append(_auto.REASON_CUDA_FALLBACK)
        if runtime is None and image is None:
            plan.runtime = "pytorch-cpu"
        if not explicit_size:
            sized = _fallback_size({}, info)
            plan.cpu, plan.ram_mb = max(plan.cpu, sized["cpu"]), max(plan.ram_mb, sized["ram_mb"])
    final = dict(options)
    run_runtime, run_image, run_gpu = runtime, image, gpu
    if runtime is None and image is None:
        run_runtime = plan.runtime
    if not sizing_fixed:
        if plan.job_class and not explicit_size:
            run_gpu = plan.job_class
        else:
            if final.get("cpu") is None:
                final["cpu"] = plan.cpu
            if final.get("ram_mb") is None:
                final["ram_mb"] = plan.ram_mb
    if prepare is None:
        raise ValueError("auto_plan needs prepare")
    kw = dict(runtime=run_runtime, image=run_image, gpu=run_gpu, default_runtime=default_runtime,
              emulate_gpu=run_accel == "cpu", **final)
    # A GPU job gets its packages from a setup job (see Client.run).
    image_ref, argv, body = prepare(command, packages=None, **kw)
    gpu_pkgs = pkgs if body.get("class") in GPU_CLASSES else []
    if pkgs and not gpu_pkgs:
        image_ref, argv, body = prepare(command, packages=pkgs, **kw)
    body = dict(body)
    body.update(image=image_ref, command=argv)
    timeout_s = int(body.get("timeout_s") or 3600)
    job_class = str(body.get("class") or "")
    if job_class:
        plan.estimate = _auto.estimate(info, job_class=job_class, timeout_s=timeout_s)
    else:
        plan.estimate = _auto.estimate(info, cpu=int(body.get("cpu") or 1), ram_mb=int(body.get("ram_mb") or 2048),
                                       timeout_s=timeout_s)
    plan.submit = {"runtime": run_runtime, "image": image_ref, "body": body, "packages": gpu_pkgs}
    return plan


def _resolve_packages(packages: Any, command: Any, sources: Optional[Dict[str, str]], runtime: Optional[str],
                      image: Optional[str], gpu_like: Any) -> Optional[List[str]]:
    """`packages=` as a list: "auto" or a file name is read through
    pogoro.packages; the image the job will likely use skips what it has."""
    if not isinstance(packages, str):
        return None if packages is None else list(packages)
    if image is None:
        rt = runtime or ("pytorch" if gpu_like else None)
        image = RUNTIMES[rt].image if rt in RUNTIMES else None
    return _packages.resolve(packages, command=command, sources=sources, image=image)


def _error_from(status: int, raw: bytes) -> PogoroError:
    try:
        err = json.loads(raw)["error"]
        details = err.get("details")
        if not isinstance(details, dict):
            details = {}
        if err.get("limit") and "limit" not in details:
            details = dict(details, limit=err.get("limit"))
        cls = {"key_limit_reached": KeyLimitExceeded,
               "idempotency_key_reused": IdempotencyKeyReused}.get(str(err.get("code")), PogoroError)
        return cls(
            status,
            str(err.get("code", "")),
            str(err.get("message", "")),
            details,
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return PogoroError(status, "unknown", raw[:200].decode("utf-8", "replace"))


def _retry_after(value: Optional[str]) -> Optional[float]:
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


def _gpu_possible(info: Dict[str, Any], packages: Optional[Sequence[str]], runtime: Optional[str],
                  image: Optional[str], options: Dict[str, Any]) -> bool:
    """Whether a GPU submit is worth trying: GPU prices are published and the
    job needs no network (GPU jobs get none)."""
    if not info.get("gpu_classes") or packages:
        return False
    if options.get("network") not in (None, "none"):
        return False
    if options.get("cpu") is not None or options.get("ram_mb") is not None:
        return False
    if runtime is not None and runtime in RUNTIMES and RUNTIMES[runtime].installer and RUNTIMES[runtime].packages:
        return False
    return True


def _why_no_gpu(info: Dict[str, Any], packages: Optional[Sequence[str]]) -> str:
    if not info.get("gpu_classes"):
        return ": Pogoro publishes no GPU price now"
    if packages:
        return ": it installs packages and GPU jobs have no network"
    return ""


def _refuse_cpu(libs: Sequence["_cuda_libs.Library"]) -> None:
    """Raise before submitting a job that would run on CPUs with a library
    that needs a real GPU."""
    need = _cuda_libs.needs_gpu(libs)
    if not need:
        return
    names = ", ".join(f"{lib.title} ({', '.join(lib.found)})" for lib in need)
    raise PogoroError(0, "gpu_required",
                      f"{names} {'needs' if len(need) == 1 else 'need'} a real NVIDIA GPU, so this job cannot run "
                      "on CPUs; run it with gpu=True", {"libraries": [lib.id for lib in need]})


def _gpu_refused(e: PogoroError) -> bool:
    if e.status == 403 and e.code == "identity_required":
        return True
    return e.status in (400, 422) and "gpu" in (e.message or "").lower()


def _fallback_size(options: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
    """4 CPUs and 8 GiB for GPU code on CPUs, within the coordinator's limits,
    unless the caller sized the job."""
    opts = dict(options)
    if opts.get("cpu") is not None or opts.get("ram_mb") is not None:
        return opts
    cpu, ram = FALLBACK_CPU, FALLBACK_RAM_MB
    max_cpu, max_ram = int(info.get("max_cpu") or 0), int(info.get("max_ram_mb") or 0)
    if max_cpu > 0:
        cpu = min(cpu, max_cpu)
    if max_ram > 0:
        step = int(info.get("ram_step_mb") or 0) or 64
        ram = min(ram, max_ram // step * step)
    opts["cpu"], opts["ram_mb"] = cpu, ram
    return opts


def _key_limits(spend_usd: Optional[float], daily: Optional[int], concurrent: Optional[int],
                expires_at: Optional[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if spend_usd is not None:
        out["monthly_spend_limit_micros"] = int(round(spend_usd * 1_000_000))
    if daily is not None:
        out["daily_job_limit"] = int(daily)
    if concurrent is not None:
        out["concurrent_job_limit"] = int(concurrent)
    if expires_at is not None:
        out["expires_at"] = expires_at
    return out


def gpu_mode(default_enabled: bool, gpu_enabled: Optional[bool], emulate_gpu: bool, gpu: Any,
             options: Dict[str, Any]) -> Optional[str]:
    """None (a plain job), "gpu" (a GPU was named), "cpu" (the CUDA fallback)
    or "auto" (a GPU when one fits, else the fallback)."""
    named_gpu = gpu not in (None, False) or (options.get("job_class") or options.get("class")) in GPU_CLASSES
    if emulate_gpu:
        if named_gpu:
            raise ValueError("emulate_gpu runs on CPUs; leave out gpu= and the GPU job_class")
        return "cpu"
    enabled = bool(default_enabled) if gpu_enabled is None else bool(gpu_enabled)
    if not enabled:
        return None
    return "gpu" if named_gpu else "auto"


def new_idempotency_key() -> str:
    """A fresh random idempotency key (32 hex characters)."""
    return uuid.uuid4().hex


def check_idempotency_key(key: str) -> str:
    """`key` if it is 1 to 128 characters of A-Z a-z 0-9 _ . : -, else ValueError."""
    if not isinstance(key, str) or not _KEY_RE.match(key):
        raise ValueError("idempotency_key must be 1 to 128 characters of A-Z a-z 0-9 _ . : -")
    return key


def fallback_idempotency_key(key: str) -> str:
    """The key of the CPU job sent after a GPU submit with `key` was refused:
    another key, and the same one each time for the same `key`."""
    if len(key) + 4 <= 128:
        return key + ":cpu"
    return hashlib.sha256(key.encode()).hexdigest() + ":cpu"


# Splitting is Pogoro's decision (since 2026-12-06): the caller never chooses it, so these options are ignored.
SPLIT_OPTIONS = ("splittable", "min_part_ram_mb", "max_parts")
SPLIT_CHOICE_GONE = ("parts=, splittable=, min_part_ram_mb= and max_parts= are ignored: Pogoro decides on its "
                     "own whether a job runs as parts, only when no single machine can run it, and only for a "
                     "program that reads PGR_PART_INDEX or PGR_PART_COUNT")
_PART_MARKERS = ("pgr_part_index", "pgr_part_count")


def _reads_parts(command: Union[str, Sequence[str], None], sources: Optional[Dict[str, str]] = None) -> bool:
    """Whether the command or a source text names a part variable (the same rule
    the coordinator applies)."""
    texts = [command if isinstance(command, str) else " ".join(str(a) for a in (command or ()))]
    texts += [str(t) for t in (sources or {}).values()]
    return any(m in t.lower() for t in texts for m in _PART_MARKERS)


def mark_parts(body: Dict[str, Any], reads_parts: bool) -> Dict[str, Any]:
    """`body` with `splittable` set when the program reads its part and the job
    is a CPU size (no class) and not a live session. The part size and count are
    left to Pogoro, which splits only when no single machine can run the job."""
    out = dict(body)
    if reads_parts and not out.get("class") and not out.get("interactive"):
        out["splittable"] = True
    return out


def split_fields(parts: int, ram_mb: Optional[int] = None, min_part_ram_mb: Optional[int] = None) -> Dict[str, Any]:
    """Deprecated, kept for callers of 0.3: the split fields `run(..., parts=N)`
    used to send. `run` no longer sends them; Pogoro chooses the parts."""
    if isinstance(parts, bool) or not isinstance(parts, int) or parts < 2:
        raise ValueError("parts must be a whole number from 2 (the coordinator's limit is in job_size()['max_parts'])")
    ram = int(ram_mb or SPLIT_DEFAULT_RAM_MB)
    if min_part_ram_mb is None:
        min_part_ram_mb = max(SPLIT_MIN_PART_RAM_MB, ram // parts // 64 * 64)
    if min_part_ram_mb * 2 > ram:
        raise ValueError(f"ram_mb {ram} is too small to split: each part needs at least {min_part_ram_mb} MB; "
                         "raise ram_mb")
    return {"splittable": True, "max_parts": parts, "min_part_ram_mb": int(min_part_ram_mb)}
