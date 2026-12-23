"""Synchronous HTTP client for the Pogoro coordinator (standard library only)."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import http.client
import ipaddress
import json
import math
import os
import pathlib
import queue
import random
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union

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

from ._version import __version__ as _VERSION

USER_AGENT = "pogoro-python/" + _VERSION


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
_KEY_RE = re.compile(r"\A[A-Za-z0-9_.:-]{1,128}\Z")
# Scopes a key gets from create_key unless others are named: enough for jobs,
# remote functions (artifacts) and their secrets; never account:admin.
DEFAULT_KEY_SCOPES = ("jobs:read", "jobs:write", "artifacts", "secrets")
# A 429 with one of these codes is a limit, not load: waiting seconds does not clear it.
NO_RETRY_CODES = frozenset({"key_limit_reached", "quota_exceeded"})
# The longest API answer read (job lists and log pages are far smaller).
MAX_RESPONSE_BYTES = 64 << 20
# Presigned storage transfers: seconds a read or write may make no progress.
TRANSFER_TIMEOUT = 60.0
# socket.timeout is not a TimeoutError before Python 3.10.
_TIMEOUTS = (TimeoutError, socket.timeout)
_NETWORK_ERRORS = (urllib.error.URLError, ConnectionError, http.client.HTTPException, OSError) + _TIMEOUTS
_NO_PICKLE = "a pogoro Client cannot be sent to a job; call pogoro.Client() inside the function"
T = TypeVar("T")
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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: the 3xx reaches the caller as an HTTPError, and
    nothing (least of all the API key) is sent to the address it names."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any,
                         newurl: str) -> Optional[urllib.request.Request]:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect())


# Presigned storage URLs are signed for one address: a redirect is refused too.
_STORAGE_OPENER = urllib.request.build_opener(_NoRedirect())
# A PUT reports no progress while the store takes the body: at least this many
# seconds per socket operation, more for a large body (at 1 MiB/s).
PUT_TIMEOUT = 600.0


def _storage_reason(e: BaseException) -> str:
    """A network error's text without the URL (a presigned URL holds a signature)."""
    reason = getattr(e, "reason", None)
    if reason is not None:
        return str(reason)
    return str(e) if isinstance(e, (TimeoutError, socket.timeout, ConnectionError)) and str(e) else type(e).__name__


def _storage_code(body: bytes) -> str:
    """An S3-style error body's `<Code>` (such as NoSuchKey), else ""."""
    m = re.search(rb"<Code>([A-Za-z0-9_.-]{1,64})</Code>", body or b"")
    return m.group(1).decode("ascii") if m else ""


def _storage_error_text(status: int, body: bytes) -> str:
    """What a storage error says, without anything a store or proxy may have
    echoed from the presigned URL (its signature): only an S3-style error
    `<Code>`, else the status."""
    code = _storage_code(body)
    if code:
        return f"storage answered HTTP {status} ({code})"
    return f"storage answered HTTP {status}"


def _redirect_refused(e: "urllib.error.HTTPError") -> "PogoroError":
    location = (e.headers.get("Location") if e.headers is not None else None) or ""
    target = urllib.parse.urlsplit(location).hostname or "another address"
    e.close()
    return PogoroError(e.code, "redirect_refused",
                       f"the server answered with a redirect to {target}; Pogoro requests never follow "
                       "redirects, so nothing was sent there")


def _expected_length(resp: Any) -> Optional[int]:
    """The body length a response announced: Content-Length when it is there
    and the body is not chunked, else None."""
    headers = getattr(resp, "headers", None)
    if headers is None:
        return None
    if "chunked" in str(headers.get("Transfer-Encoding") or "").lower():
        return None
    value = headers.get("Content-Length")
    try:
        n = int(str(value).strip()) if value is not None else -1
    except ValueError:
        return None
    return n if n >= 0 else None


def _check_complete(resp: Any, got: int) -> None:
    """Raise when fewer bytes arrived than the response announced (a read
    with a size returns short at EOF instead of raising)."""
    want = _expected_length(resp)
    if want is not None and got < want:
        raise PogoroError(0, "connection", f"the answer was cut off: {got} of {want} bytes arrived")


def _read_capped(resp: Any, limit: int) -> bytes:
    raw: bytes = resp.read(limit + 1)
    if len(raw) > limit:
        raise PogoroError(0, "response_too_large", f"the answer is larger than {limit} bytes")
    _check_complete(resp, len(raw))
    return raw


# Waits longer than this are taken as this (about 30 days): a socket or a
# deadline cannot overflow.
MAX_TIMEOUT = 30 * 24 * 3600.0


def _seconds(value: Any, name: str) -> float:
    """A timeout in seconds: a number from 0 (negative is 0), at most MAX_TIMEOUT."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number of seconds")
    v = float(value)
    if math.isnan(v):
        raise ValueError(f"{name} must be a number of seconds, not NaN")
    return min(max(v, 0.0), MAX_TIMEOUT)


def _model(make: Callable[[Any], T], data: Any, what: str) -> T:
    """`make(data)` for an API answer; PogoroError `invalid_response` when the
    answer does not have the shape the API promises."""
    if not isinstance(data, dict):
        raise PogoroError(200, "invalid_response", f"the server's {what} is not an object")
    try:
        return make(data)
    except (TypeError, ValueError, KeyError, AttributeError) as e:
        raise PogoroError(200, "invalid_response", f"the server's {what} is malformed ({e})") from None


_INT_FIELDS = ("cpu", "ram_mb", "timeout_s", "attempt", "estimated_cost_micros", "running_cost_micros")


def _job(data: Any) -> Job:
    """A Job from an API answer, checked: an id and a status (strings) and
    whole numbers where the API sends them."""
    def make(d: Dict[str, Any]) -> Job:
        if not isinstance(d.get("id"), str) or not d.get("id") or not isinstance(d.get("status"), str):
            raise ValueError("no id or status")
        d = dict(d)
        for f in _INT_FIELDS:
            v = d.get(f)
            if v is None:
                d.pop(f, None)
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{f} is not a number")
            else:
                d[f] = int(v)
        return Job.from_api(d)
    return _model(make, data, "job")


def _tls_refused(e: BaseException) -> bool:
    reason = getattr(e, "reason", e)
    return isinstance(reason, ssl.SSLCertVerificationError) or \
        (isinstance(reason, ssl.SSLError) and "CERTIFICATE_VERIFY_FAILED" in str(reason))


def _q(part: Any) -> str:
    """One URL path segment: an id from a caller or a server, quoted."""
    return urllib.parse.quote(str(part), safe="")


def _transient(e: "PogoroError") -> bool:
    """Whether an API error is passing (a dropped connection, a timeout, 429 or
    5xx), so a wait goes on through it instead of giving up."""
    if e.code in NO_RETRY_CODES:
        return False
    if e.code == "invalid_response":  # a garbled answer (a proxy's page, a cut-off body)
        return True
    return (e.status == 0 and e.code == "connection") or e.status == 429 or 500 <= e.status <= 599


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
    making a second one. A 429 for a key limit or quota is never retried.

    API requests never follow redirects (a 3xx raises `redirect_refused`), so
    the key goes only to `base_url`. A Client cannot be pickled: shipping one to
    a job (in a closure or as an argument of a remote function) would hand your
    API key to the host that runs it; make a Client inside the function."""

    def __repr__(self) -> str:
        # Never show the token.
        return f"Client({self.base_url!r})"

    def __reduce__(self) -> Any:
        raise TypeError(_NO_PICKLE)

    def __copy__(self) -> "Client":
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        return new

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Client":
        return self.__copy__()

    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None, *, timeout: float = 30.0,
                 max_retries: int = 3, retry_base: float = 0.5, retry_max: float = 10.0,
                 sleep: Callable[[float], Any] = time.sleep,
                 allow_insecure: bool = False, gpu_enabled: Optional[bool] = None,
                 transfer_timeout: float = TRANSFER_TIMEOUT):
        """`Client()` with no arguments finds the server and API key on its own; see `resolve_login`.

        `gpu_enabled=True` (or PGR_GPU_ENABLED=1) turns GPU mode on for every job
        this client runs; see `run`. `timeout` is the seconds an API request may
        wait for the server; `transfer_timeout` is the seconds an upload or
        download to storage may go without progress (there is no cap on its
        total time, so large files are not cut off); a PUT, which reports no
        progress, gets at least PUT_TIMEOUT seconds, more for a large body."""
        server, tok = resolve_login(base_url, token)
        self.base_url = check_server_url(server, allow_insecure=allow_insecure)
        self._token = tok
        self.allow_insecure = bool(allow_insecure)
        self.timeout = _seconds(timeout, "timeout")
        self.transfer_timeout = _seconds(transfer_timeout, "transfer_timeout")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a whole number from 0")
        for name, value in (("retry_base", retry_base), ("retry_max", retry_max)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number of seconds from 0")
        self.max_retries = max_retries
        self.retry_base = retry_base
        self.retry_max = retry_max
        self._sleep = sleep
        if gpu_enabled is None:
            gpu_enabled = _env.getenv("GPU_ENABLED").lower() in ("1", "true", "yes", "on")
        self.gpu_enabled = bool(gpu_enabled)
        self._setups = _Setups()
        self._transfers: "OrderedDict[str, Tuple[Any, _relay.Transfer]]" = OrderedDict()
        self._transfers_lock = threading.Lock()

    # -- transport ---------------------------------------------------------
    def _request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None,
                 query: Optional[Dict[str, Any]] = None) -> Any:
        return self._exchange(method, path, body, query)[0]

    def _exchange(self, method: str, path: str, body: Optional[Dict[str, Any]] = None,
                  query: Optional[Dict[str, Any]] = None,
                  idempotency_key: str = "", timeout: Optional[float] = None,
                  deadline: Optional[float] = None, retry: bool = False,
                  raw: Optional[bytes] = None) -> Tuple[Any, Any]:
        """(decoded body, response headers). A request with `idempotency_key` is
        retried like a GET, since a repeat cannot make a second job.

        With `deadline` (time.monotonic()), no try starts or waits past it.
        `retry=True` retries a request that is safe to repeat (a cancel) like a GET.
        `raw`, when given, is sent as the body's bytes (a setup job's canonical
        JSON); else `body` is sent as json.dumps makes it, byte for byte as in
        0.5.0, since the server hashes the raw bytes for an idempotency key."""
        url = self.base_url + "/v1" + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(url, data=data, method=method)
        # Unredirected: never copied onto a request to another address.
        req.add_unredirected_header("Authorization", "Bearer " + self._token)
        req.add_header("Accept", "application/json")
        req.add_header("User-Agent", USER_AGENT)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if idempotency_key:
            req.add_header(IDEMPOTENCY_HEADER, idempotency_key)
        safe = method == "GET" or bool(idempotency_key) or retry
        statuses = KEYED_RETRY_STATUSES if idempotency_key else RETRY_STATUSES
        attempt = 0
        limit = self.timeout if timeout is None else _seconds(timeout, "timeout")
        while True:
            retry_after = None
            wait_for = limit
            if deadline is not None:
                wait_for = min(limit, max(0.05, deadline - time.monotonic()))
            try:
                with _OPENER.open(req, timeout=wait_for) as resp:
                    raw = _read_capped(resp, MAX_RESPONSE_BYTES)
                    headers = resp.headers
                    status = resp.status
                return _decode(status, raw), headers
            except urllib.error.HTTPError as e:
                if 300 <= e.code < 400:
                    raise _redirect_refused(e) from None
                err = _error_from(e.code, e.read(1 << 20))
                e.close()
                retryable = e.code in statuses and (safe or e.code == 429) and err.code not in NO_RETRY_CODES
                retry_after = _retry_after(e.headers.get("Retry-After"))
            except _NETWORK_ERRORS as e:
                if _tls_refused(e):
                    # A certificate that does not verify is not passing: never retried or waited out.
                    raise PogoroError(0, "tls", f"the server's TLS certificate did not verify: {e}") from None
                if not safe:
                    raise PogoroError(0, "connection", str(e) or type(e).__name__) from None
                err, retryable = PogoroError(0, "connection", str(e) or type(e).__name__), True
            if not retryable or attempt >= self.max_retries:
                raise err
            delay = min(self.retry_max, self.retry_base * (2 ** min(attempt, 30)))
            # Retry-After is honoured up to retry_max: a server or proxy cannot stall the client longer.
            wait = max(delay, retry_after) if retry_after is not None else delay * random.uniform(0.5, 1.0)
            wait = min(wait, self.retry_max)
            if deadline is not None and time.monotonic() + wait >= deadline:
                raise err
            self._sleep(wait)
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
        `IdempotencyKeyReused`. (A key with no record of its own whose 0.5.0
        CPU fallback is stored under `key:cpu` is answered by the coordinator
        with that CPU job, whatever the body.)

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
        key = check_idempotency_key(idempotency_key) if idempotency_key is not None else new_idempotency_key()
        transfer = self._transfer(uploads, transport, inputs_mode, options, key=key)
        if transfer is not None:
            options["inputs"] = list(options.get("inputs") or []) + transfer.inputs
        if legacy_command is not None:
            if image is not None or runtime is not None:
                raise ValueError("run(image, command) takes no runtime= or image=")
            if not isinstance(command, str):
                raise TypeError("run(image, command): image must be a string")
            image, command = command, legacy_command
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
            prepared = self._with_packages(body, plan.submit.get("packages"), libs, image, key)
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
                return self._with_packages(body, packages, libs, image, key)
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
        transfer = self._transfer(uploads, transport, inputs_mode, body, key=key)
        if transfer is not None:
            body["inputs"] = list(body.get("inputs") or []) + transfer.inputs
        return self._submit(body, key=key, relay=transfer)

    def _transfer(self, uploads: Union[Mapping[str, str], Iterable[Tuple[str, str]], None], transport: str,
                  inputs_mode: Optional[str], options: Mapping[str, Any],
                  key: str = "") -> Optional["_relay.Transfer"]:
        """How `uploads` reach the job (see `run`): checked and hashed now, and
        for relay or auto, the relay list fetched, verified and ranked.

        A submit sent again with the same idempotency key (run_many after a
        passing failure or a key limit) reuses the same transfer, so its body
        (the relay key included) is the same and the coordinator replays it."""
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
        mode = inputs_mode or _relay.INPUTS_DURABLE
        sig = (transport, mode, project, tuple((u.local, u.job_path, u.sha256) for u in files))
        with self._transfers_lock:
            known = self._transfers.get(key) if key else None
            if known is not None and known[0] == sig:
                self._transfers.move_to_end(key)
                return known[1]
        t = _relay.Transfer(transport, mode, files, project)
        try:
            t.plan(self, stored_inputs=bool(options.get("inputs")))
        except _relay.RelayError as e:
            raise PogoroError(0, "relay", str(e)) from None
        if key:
            with self._transfers_lock:
                self._transfers[key] = (sig, t)
                while len(self._transfers) > 256:
                    self._transfers.popitem(last=False)
        return t

    def _submit(self, body: Dict[str, Any], setup_job: str = "", *, key: str = "", fallback: str = "",
                relay: Optional["_relay.Transfer"] = None, recover: bool = True, canonical: bool = False) -> Job:
        """POST /v1/jobs. `setup_job` is the package setup job the body waits
        for (never cancelled, whatever happens to this submit).

        A keyed GPU body with packages that is answered `idempotency_key_reused`
        is sent again as the earlier submit with that key may have sent it (see
        _Setups.recover): waiting for the setup job of its packages when this
        one did not (the packages were stored since), or not waiting when this
        one did (they were gone since), so a redelivery gets its job back."""
        keyed = bool(key)
        key = key or new_idempotency_key()
        built = body  # what the caller built, before any relay fields
        if relay is not None:
            try:
                body = relay.attach(self, body)
            except _relay.RelayError as e:
                raise PogoroError(0, "relay", str(e)) from None
        try:
            data, headers = self._exchange("POST", "/jobs", body, idempotency_key=key,
                                           raw=canonical_json(body) if canonical else None)
        except IdempotencyKeyReused:
            got = None
            if recover and keyed and body.get("class") in GPU_CLASSES:
                got = self._setups.recover(self, key, built, setup_job, relay)
            if got is None:
                raise
            data, headers, setup_job = got
        job = _job(data)
        replayed = str((headers or {}).get(REPLAYED_HEADER) or "").strip().lower() == "true"
        if replayed and str(body.get("class") or "").startswith("gpu.") and _is_cpu_job(job):
            # A CPU job for a GPU body: an earlier submit with this key fell
            # back, or the coordinator answered a key with no record of its own
            # with the job under its 0.5.0 fallback key (key:cpu).
            fallback = fallback or "an earlier submit with this idempotency key ran on CPUs"
        if fallback:
            setup_job = ""  # a CPU job waits for no setup job
        if fallback or replayed or setup_job:
            job = dataclasses.replace(job, fallback=fallback, replayed=replayed, setup_job=setup_job)
        if relay is not None:
            job = relay.deliver(self, job)
        return job

    def _submit_or_fall_back(self, gpu: Tuple[Dict[str, Any], str], cpu_body: Callable[[], Dict[str, Any]],
                             key: str = "", relay: Optional["_relay.Transfer"] = None) -> Job:
        """Submit a GPU job (body, setup job id); if the coordinator refuses it
        for a GPU reason (no GPU hosts, account not verified for GPUs), submit
        the CPU fallback instead, under the same idempotency key.

        A refused submit stores nothing, so the key is still free for the CPU
        body, and this never runs a job twice. When the GPU body is answered
        `idempotency_key_reused`, an earlier submit with this key (one that fell
        back) stored the CPU body: sending it again returns that job. When the
        CPU body is refused as reused too, the key belongs to some other job,
        and the GPU submit's error is raised. A setup job the GPU body waits
        for is never cancelled (see _Setups)."""
        key = key or new_idempotency_key()
        try:
            # A reused key is tried as the CPU fallback first, so a key that fell
            # back never makes a setup job; the setup job recovery (see _submit)
            # runs only when that is reused too.
            return self._submit(*gpu, key=key, relay=relay, recover=False)
        except PogoroError as e:
            reused = isinstance(e, IdempotencyKeyReused)
            if not (reused or _gpu_refused(e)):
                raise
            try:
                body = cpu_body()
            except PogoroError as r:
                if reused:
                    return self._recover_or(e, gpu, key, relay)
                if r.code != "gpu_required":
                    raise
                raise PogoroError(0, r.code, f"the GPU job was refused ({e.message}), and {r.message}",
                                  r.details) from None
            why = ("an earlier submit with this idempotency key ran on CPUs" if reused
                   else f"the GPU job was refused ({e.message})")
            try:
                return self._submit(body, key=key, relay=relay, fallback=why)
            except IdempotencyKeyReused:
                if reused:
                    return self._recover_or(e, gpu, key, relay)
                raise e from None

    def _recover_or(self, e: PogoroError, gpu: Tuple[Dict[str, Any], str], key: str,
                    relay: Optional["_relay.Transfer"]) -> Job:
        """The GPU body sent again with setup job recovery (see _submit), when
        it can apply; else `e` is raised."""
        if self._setups.has(key):
            try:
                return self._submit(*gpu, key=key, relay=relay)
            except IdempotencyKeyReused:
                pass
        raise e from None

    def _with_packages(self, body: Dict[str, Any], packages: Optional[Sequence[str]],
                       libs: Sequence["_cuda_libs.Library"], image: Optional[str],
                       key: str = "") -> Tuple[Dict[str, Any], str]:
        """A GPU job's body with its packages ready, and the id of the setup job
        that installs them ("" when they were installed before, or none are
        needed). See pogoro.gpu_setup.

        The setup job's key comes from its package set (`pgr-setup:<sha256>`),
        so every call with the same packages, and every retry or redelivery of
        `key` (the GPU job's idempotency key), gets the same setup job and
        sends the same body. The SDK never cancels a setup job."""
        ps = _gpu_setup.package_set(body["image"], packages, libs, known_image=image is None, arch=body.get("arch"))
        if ps is None:
            return body, ""
        if body["image"] == RUNTIMES["cuda"].image:
            raise ValueError("the cuda runtime has no Python, so it cannot take packages ("
                             + ", ".join(ps.packages) + "); use runtime='pytorch' or your own image")
        project = str(body.get("project_id") or self.default_project_id())
        setup = self._setups.setup_for(self, ps, project)
        if key:
            self._setups.remember(key, ps, project, body)
        return _gpu_setup.add_packages(body, ps, project, setup or None), setup

    def _artifacts_ready(self, project_id: str, names: Sequence[str]) -> bool:
        """Whether every named artifact exists in the project and its file was
        written. The server lists a job's output only once that job has
        succeeded (it publishes the artifact row then), so a setup job still
        queued or running has no row yet.

        Only a definite answer says no: a name missing from the listing, or a
        404 for its file (or a 403 whose S3 code is NoSuchKey). A 403 otherwise
        (an expired or skewed signature, a policy, a firewall) says nothing
        about the file and is raised; a passing failure (5xx, 429, a dropped
        connection, a timeout) is retried and then raised. Neither is read as
        "not stored", which would send a body that differs from an earlier
        try's."""
        found: Dict[str, str] = {}
        wanted = set(names)
        for a in self.list_artifacts(project_id=project_id):
            # Newest first: the first one of each name is the one a job would take.
            if a.get("name") in wanted and a.get("version", "v1") == "v1" and a.get("name") not in found:
                found[str(a.get("name"))] = str(a.get("id"))
        if not all(n in found for n in names):
            return False
        for n in names:
            try:
                got = self._request("GET", f"/artifacts/{_q(found[n])}/get")
            except PogoroError as e:
                if e.status == 404:
                    return False
                raise
            url = got.get("url") if isinstance(got, dict) else None
            if not isinstance(url, str):
                raise PogoroError(200, "invalid_response", "the server's artifact download answer has no url")
            if not self._file_written(url):
                return False
        return True

    def _file_written(self, url: str) -> bool:
        """Whether a presigned file exists: its first byte is read (416: an empty
        file, which exists). 404, or 403 NoSuchKey: it does not. Another 403 is
        raised; a passing failure is retried like a read, then raised."""
        attempt = 0
        while True:
            try:
                self._raw(urllib.request.Request(url, method="GET", headers={"Range": "bytes=0-0"}), max_bytes=1 << 16)
                return True
            except PogoroError as e:
                if e.status == 416:
                    return True
                if e.status == 404 or (e.status == 403 and e.details.get("storage_code") == "NoSuchKey"):
                    return False
                if not _transient(e) or attempt >= self.max_retries:
                    raise
            self._sleep(min(self.retry_max, self.retry_base * (2 ** min(attempt, 30))))
            attempt += 1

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
        A status read that fails for a passing reason (connection, timeout, 429,
        5xx) is tried again until the timeout and never cancels the job; an error
        such as 401 or 404 is raised without cancelling it.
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
        out = _Tail(max_output_bytes)
        seq = 0

        def drain() -> None:
            # Logs are best effort: a failed log read must never cancel or fail the job.
            try:
                _drain()
            except PogoroError:
                pass

        drain_by = time.monotonic() + _seconds(timeout, "timeout")

        def _drain() -> None:
            nonlocal seq
            for chunk in self.logs(job_id, after_seq=seq):
                if time.monotonic() > drain_by + 5:
                    return  # logs are best effort: never past the deadline
                seq = max(seq, chunk.seq)
                if on_log is not None:
                    on_log(chunk.text)
                out.add(chunk.text)

        try:
            job = self.wait(job_id, timeout=timeout, max_cost_micros=limit, on_poll=lambda _j: drain())
        except BudgetExceeded:
            raise  # wait() already cancelled it
        except WaitTimeout:
            if cancel_on_exit:
                self._cancel_quietly(job_id)
            raise
        except PogoroError:
            # 401, 403, 404: this client cannot see the job; cancelling would fail the same way.
            raise
        except BaseException:
            # Interrupted (KeyboardInterrupt), or the caller's on_log raised: the caller gives up.
            if cancel_on_exit:
                self._cancel_quietly(job_id)
            raise
        drain()  # the last lines can land after the final status
        return Result(job=job, output=out.text(), truncated=out.truncated)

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
        limit of jobs at once is submitted again when one finishes (until the
        job's `timeout`), so `parallel` may be set higher than that limit. A
        failed job is a Result like any other. An error is raised once the
        running jobs end, or, with `keep_going=True`, put in its place while the
        rest run: a timeout or an interrupt cancels the running jobs first, and
        any other error (a refused submit, a 404) stops new submits and lets the
        running jobs finish. A passing failure (a dropped connection, a timeout, 429,
        5xx) is not an error: the submit is sent again with the same key and the
        status read again, up to the job's `timeout`, and nothing is cancelled.
        `on_done(index, result)` is called as each one ends.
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
        return _job(self._request("GET", f"/jobs/{_q(job_id)}"))

    def _get_by(self, job_id: str, deadline: float) -> Job:
        """`get`, with its tries bounded by `deadline` (a wait's)."""
        return _job(self._exchange("GET", f"/jobs/{_q(job_id)}", deadline=deadline)[0])

    def cancel(self, job_id: str) -> None:
        """Cancel a job. Cancelling is safe to repeat, so a passing failure (a
        dropped connection, a 5xx) is retried like a read."""
        self._exchange("POST", f"/jobs/{_q(job_id)}/cancel", retry=True)

    def list(self, *, limit: int = 50) -> List[Job]:
        """The newest `limit` jobs. The API has no cursor for /jobs."""
        data = self._request("GET", "/jobs", query={"limit": limit})
        if not isinstance(data, dict) or not isinstance(data.get("jobs") or [], list):
            raise PogoroError(200, "invalid_response", "the server's job list is malformed")
        return [_job(j) for j in data.get("jobs") or []]

    def wait(self, job_id: str, *, timeout: float = 600.0, poll: float = 1.0, backoff: float = 1.5,
             max_poll: float = 15.0, max_cost_micros: Optional[int] = None,
             on_poll: Optional[Callable[[Job], Any]] = None) -> Job:
        """Poll until the job is terminal. The poll interval grows by `backoff` up to `max_poll`.

        With `max_cost_micros`, a job whose cost passes it is cancelled and
        BudgetExceeded is raised. `on_poll(job)` is called after each read.

        A status read that fails for a passing reason (a dropped connection, a
        timeout, 429, 5xx) is tried again at the next poll until `timeout`, so
        a network blip never ends the wait; WaitTimeout is raised then. Other
        errors (401, 403, 404) are raised at once. wait never cancels the job,
        except for the budget.
        """
        deadline = time.monotonic() + _seconds(timeout, "timeout")
        status = "unknown"
        while True:
            try:
                # Each read, retries included, ends by the deadline.
                job = self._get_by(job_id, deadline)
            except PogoroError as e:
                if not _transient(e):
                    raise
                if time.monotonic() >= deadline:
                    raise WaitTimeout(job_id, status) from e
                self._sleep(min(poll, max(0.0, deadline - time.monotonic())))
                poll = min(max_poll, poll * backoff)
                continue
            status = job.status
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
            page = _model(LogPage.from_api, self._request("GET", f"/jobs/{_q(job_id)}/logs", query=query), "log page")
            if not page.chunks:
                return
            fresh = [c for c in page.chunks if c.seq > after_seq]
            for chunk in fresh:
                yield chunk
            nxt = max([page.next_seq] + [c.seq for c in fresh])
            if not fresh or nxt <= after_seq:
                return  # a server that does not move past after_seq: stop, never loop
            after_seq = nxt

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
        return self._request("PATCH", f"/keys/{_q(key_id)}", body) or {}

    def delete_key(self, key_id: str) -> None:
        """Revoke a key at once; requests that use it then get 401."""
        self._request("DELETE", f"/keys/{_q(key_id)}")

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
        out: Dict[str, Any] = self._request("GET", f"/schedules/{_q(schedule_id)}")
        return out

    def update_schedule(self, schedule_id: str, *, name: Optional[str] = None, cron: Optional[str] = None,
                        job: Optional[Dict[str, Any]] = None, enabled: Optional[bool] = None) -> Dict[str, Any]:
        """Change only the fields given; the rest keep their value."""
        body = {k: v for k, v in (("name", name), ("cron", cron), ("job", job), ("enabled", enabled)) if v is not None}
        out: Dict[str, Any] = self._request("PATCH", f"/schedules/{_q(schedule_id)}", body)
        return out

    def delete_schedule(self, schedule_id: str) -> None:
        self._request("DELETE", f"/schedules/{_q(schedule_id)}")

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
                return self._request("POST", f"/artifacts/{_q(art)}/multipart", req) or {}
            try:
                _uploads.upload_parts(sign, self._put_part, body, size)
            except _uploads.UploadError as e:
                raise PogoroError(0, "storage", str(e)) from None
        else:
            req = urllib.request.Request(created["put_url"], data=body, method="PUT")
            for k, v in (created.get("headers") or {}).items():
                if k.lower() != "authorization":
                    req.add_header(k, v)
            if not req.has_header("Content-length"):
                req.add_header("Content-Length", str(size))
            self._raw(req)
        self._request("POST", f"/artifacts/{_q(art)}/complete", {"digest": "sha256:" + hexdigest, "size_bytes": size})
        return art

    def _put_part(self, url: str, headers: Mapping[str, str], part: bytes) -> str:
        """PUT one part with exactly the signed headers; return its ETag. Errors
        never carry the URL, which holds a signature."""
        try:
            req = urllib.request.Request(url, data=part, method="PUT")
            for k, v in headers.items():
                if k.lower() != "authorization":
                    req.add_header(k, v)
            if not req.has_header("Content-length"):
                req.add_header("Content-Length", str(len(part)))
            with self._storage_open(req) as resp:
                resp.read(1 << 20)
                etag = resp.headers.get("ETag") or ""
        except PogoroError as e:
            raise _uploads.UploadError(f"PUT status {e.status}" if e.status else f"PUT failed: {e.message}") from None
        except ValueError:
            raise _uploads.UploadError("the part URL is not valid") from None
        except _NETWORK_ERRORS as e:
            raise _uploads.UploadError(f"PUT failed: {type(e).__name__}") from None
        if not etag:
            raise _uploads.UploadError("PUT answered no ETag")
        return etag

    def list_artifacts(self, *, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Your artifacts (id, name, version, digest, size_bytes, ...), newest
        first; with `project_id`, that project's only. The API returns the
        whole list at once (it has no paging for artifacts)."""
        arts = (self._request("GET", "/artifacts") or {}).get("artifacts") or []
        return [dict(a) for a in arts if isinstance(a, dict) and
                (project_id is None or str(a.get("project_id", project_id)) == str(project_id))]

    def _artifact(self, project_id: str, name: str, version: str = "v1") -> Optional[Dict[str, Any]]:
        """The newest name@version in `project_id`, as listed, or None."""
        for a in self.list_artifacts(project_id=project_id):
            if a.get("name") == name and a.get("version", "v1") == version:
                return a
        return None

    def find_artifact(self, project_id: str, name: str, *, version: str = "v1") -> Optional[str]:
        """The id of the newest name@version in `project_id`, or None."""
        a = self._artifact(project_id, name, version)
        return None if a is None else str(a["id"])

    def _artifact_url(self, artifact_id: str) -> str:
        url = (self._request("GET", f"/artifacts/{_q(artifact_id)}/get") or {}).get("url")
        if not isinstance(url, str) or not url:
            raise PogoroError(0, "invalid_response", "the server gave no download URL for the artifact")
        return url

    def download_artifact(self, artifact_id: str, *, max_bytes: Optional[int] = None) -> bytes:
        """The bytes of an artifact, fetched through its presigned GET URL.
        With `max_bytes`, a larger artifact raises PogoroError
        `response_too_large` instead of being read whole into memory; use
        `download_file` for large files."""
        return self._raw(urllib.request.Request(self._artifact_url(artifact_id), method="GET"), max_bytes=max_bytes)

    def download_file(self, artifact_id: str, path: Union[str, "os.PathLike[str]"]) -> int:
        """Stream an artifact to the file `path` (written next to it first and
        moved into place when complete) and return its size in bytes. Only one
        block is held in memory, and a download is cut off only when it makes
        no progress for `transfer_timeout` seconds.

        The file is checked against the artifact's listed size and SHA-256
        (PogoroError `size_mismatch` or `digest_mismatch`, and `connection`
        for a body cut off on the way); an artifact that lists neither (one
        not complete yet) is refused (`invalid_response`)."""
        rec = self._request("GET", f"/artifacts/{_q(artifact_id)}")
        if not isinstance(rec, dict):
            raise PogoroError(200, "invalid_response", "the server's artifact record is malformed")
        digest, listed = rec.get("digest"), rec.get("size_bytes")
        m = re.fullmatch(r"(?:sha256:)?([0-9a-fA-F]{64})", digest) if isinstance(digest, str) else None
        want_hex = m.group(1).lower() if m else None
        want_size = listed if isinstance(listed, int) and not isinstance(listed, bool) and listed >= 0 else None
        if want_hex is None and want_size is None:
            raise PogoroError(200, "invalid_response", f"artifact {artifact_id} lists no size or SHA-256 to check "
                              "the download against (it may not be complete yet)")
        req = urllib.request.Request(self._artifact_url(artifact_id), method="GET")
        target = pathlib.Path(path)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.part")
        size = 0
        h = hashlib.sha256()
        try:
            with self._storage_open(req) as resp, open(tmp, "wb") as f:
                try:
                    for block in iter(lambda: resp.read(1 << 20), b""):
                        f.write(block)
                        h.update(block)
                        size += len(block)
                except _NETWORK_ERRORS as e:
                    raise PogoroError(0, "connection", _storage_reason(e)) from None
                _check_complete(resp, size)
            if want_size is not None and size != want_size:
                raise PogoroError(0, "size_mismatch", f"artifact {artifact_id}: {size} bytes arrived, "
                                  f"{want_size} are listed")
            if want_hex is not None and h.hexdigest() != want_hex:
                raise PogoroError(0, "digest_mismatch", f"artifact {artifact_id}: the file's SHA-256 is not the "
                                  "listed one")
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return size

    def put_secret(self, project_id: str, name: str, value: str) -> None:
        self._request("PUT", f"/projects/{_q(project_id)}/secrets/{_q(name)}", {"value": value})

    def delete_secret(self, project_id: str, name: str) -> None:
        self._request("DELETE", f"/projects/{_q(project_id)}/secrets/{_q(name)}")

    def _storage_open(self, req: urllib.request.Request) -> Any:
        """Open a presigned storage URL. The URL carries its own signature, so
        the API key is never sent (this opener has no way to add it); it must
        be https unless the client allows insecure servers or it is a loopback
        address, and a redirect is refused (`redirect_refused`).
        `transfer_timeout` limits the connect and each read and write, never
        the whole transfer."""
        u = urllib.parse.urlsplit(req.full_url)
        if u.scheme != "https" and not (u.scheme == "http" and (self.allow_insecure or _is_loopback(u.hostname or ""))):
            raise PogoroError(0, "insecure_storage_url",
                              f"the storage URL is not https (host {u.hostname or '?'}); refusing to send data there")
        if req.get_header("Authorization") is not None:
            raise PogoroError(0, "invalid_request", "a storage request never carries an Authorization header")
        timeout = self.transfer_timeout
        if req.get_method() == "PUT":
            size = int(req.get_header("Content-length") or 0)
            timeout = max(timeout, PUT_TIMEOUT, size / float(1 << 20))
        try:
            return _STORAGE_OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if 300 <= e.code < 400:
                raise _redirect_refused(e) from None
            body = e.read(1 << 12)
            e.close()
            code = _storage_code(body)
            raise PogoroError(e.code, "storage", _storage_error_text(e.code, body),
                              {"storage_code": code} if code else None) from None
        except _NETWORK_ERRORS as e:
            raise PogoroError(0, "connection", _storage_reason(e)) from None

    def _raw(self, req: urllib.request.Request, *, max_bytes: Optional[int] = None) -> bytes:
        # Presigned URLs carry their own authorization: never send the API token there.
        with self._storage_open(req) as resp:
            try:
                if max_bytes is None:
                    raw: bytes = resp.read()
                else:
                    raw = _read_capped(resp, max_bytes)
            except _NETWORK_ERRORS as e:
                raise PogoroError(0, "connection", _storage_reason(e)) from None
            _check_complete(resp, len(raw))
            return raw


class _Tail:
    """The last `limit` bytes of a job's output, kept as it arrives: whole
    chunks while they fit, and of a chunk larger than `limit` only its tail,
    cut at a UTF-8 character boundary. Only contiguous text is ever joined."""

    def __init__(self, limit: int):
        self.limit = max(0, int(limit))
        self.parts: List[bytes] = []
        self.size = 0
        self.truncated = False

    def add(self, text: str) -> None:
        raw = text.encode("utf-8", "replace")
        if len(raw) > self.limit:
            raw = _utf8_tail(raw, self.limit)
            self.parts, self.size, self.truncated = [], 0, True
        self.parts.append(raw)
        self.size += len(raw)
        while self.size > self.limit and self.parts:
            self.size -= len(self.parts.pop(0))
            self.truncated = True

    def text(self) -> str:
        return b"".join(self.parts).decode("utf-8", "replace")


def _utf8_tail(raw: bytes, limit: int) -> bytes:
    """The last `limit` bytes of UTF-8 `raw`, starting on a character boundary."""
    tail = raw[-limit:] if limit else b""
    i = 0
    while i < len(tail) and i < 4 and (tail[i] & 0xC0) == 0x80:
        i += 1  # skip continuation bytes of a character cut in half
    return tail[i:]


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


def _cancels_all(stop: BaseException) -> bool:
    """Whether what stopped a batch cancels its running jobs: the caller
    stopping it, a job's deadline, the budget, or an interrupt."""
    return isinstance(stop, (_Closed, WaitTimeout, BudgetExceeded)) or not isinstance(stop, Exception)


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
        self.stop: Optional[BaseException] = None  # the first error: raised to the caller
        # Set by anything that cancels the running jobs (the deadline, the budget,
        # an interrupt, close()), even when another item's error stopped the batch first.
        self.halt = False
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
            self.halt = True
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
        deadline = time.monotonic() + self.timeout
        while True:
            with self.lock:
                if self.stop is not None:
                    return _SKIPPED
            try:
                job = client.run(cmd, **opts)
                break
            except KeyLimitExceeded as e:
                if e.limit != "concurrent_jobs" or time.monotonic() + delay >= deadline:
                    raise
                client._sleep(delay)  # a slot frees when one of ours ends
                delay = min(delay * 2, 30.0)
            except PogoroError as e:
                # A passing failure (connection, 5xx) of this item's submit: the
                # same key makes sending it again safe, and the rest go on.
                # A failed relay delivery cancelled the job it made (details
                # job_id): sending the key again would only replay that job.
                if not _transient(e) or (e.details or {}).get("job_id") or time.monotonic() + delay >= deadline:
                    raise
                client._sleep(delay)
                delay = min(delay * 2, 30.0)
        with self.lock:
            self.live[job.id] = True
            stopping = self.halt
        try:
            if stopping:  # stopped (deadline, budget, interrupt) while this one was being submitted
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
            if self.limit is not None and self.spent > self.limit:
                self.halt = True
                if self.stop is None:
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
                    if _cancels_all(e):
                        self.halt = True
        finally:
            # Only the deadline, the budget or an interrupt cancels the jobs still
            # running; another item's error (a refused submit, a 404) only
            # stops new submits, and the running ones finish.
            with self.lock:
                ids = list(self.live) if self.halt else []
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
    """Retry-After in seconds; None when absent, negative, not finite or not a number
    (an HTTP date is ignored too: the client's own backoff applies)."""
    if value is None or not re.fullmatch(r"[0-9]{1,12}(\.[0-9]{1,6})?", value.strip(), re.ASCII):
        return None  # delay-seconds only: ASCII digits (not an HTTP date, "1_000" or other scripts' digits)
    return float(value.strip())


def _decode(status: int, raw: bytes) -> Any:
    """A successful answer's JSON; PogoroError when it is not JSON (a captive
    portal or a proxy's page, say)."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        raise PogoroError(status, "invalid_response",
                          "the server's answer is not JSON: " + raw[:120].decode("utf-8", "replace")) from None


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


_RESERVED_KEY_RE = re.compile(r"\Apgr-setup:|:cpu\Z")


def check_idempotency_key(key: str) -> str:
    """`key` if it is 1 to 128 characters of A-Z a-z 0-9 _ . : -, else
    ValueError. Keys starting with `pgr-setup:` (setup jobs) or ending in
    `:cpu` (the old CPU fallback) are reserved for keys the SDK makes, so a
    caller's key can never collide with them."""
    if not isinstance(key, str) or not _KEY_RE.match(key):
        raise ValueError("idempotency_key must be 1 to 128 characters of A-Z a-z 0-9 _ . : -")
    if _RESERVED_KEY_RE.search(key):
        raise ValueError("idempotency_key may not start with pgr-setup: or end in :cpu (reserved for keys the SDK makes)")
    return key


# Setup jobs (the same design in all three SDKs). The SDK never cancels a
# setup job: cancelling one that a stored GPU job waits on would strand that
# job, while an extra setup job costs at most about an hour of 2-CPU time and
# leaves the package cache that the next call reuses.
SETUP_KEY_PREFIX = "pgr-setup:"
# pgr-setup:<sha256>, then :2 and :3 when the one before failed or was cancelled.
MAX_SETUP_TRIES = 3


def canonical_json(value: Any) -> bytes:
    """The canonical JSON the three SDKs hash: sorted keys, no whitespace, UTF-8."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def setup_idempotency_key(setup_body: Mapping[str, Any], n: int = 1) -> str:
    """The idempotency key of a setup job: `pgr-setup:` and the SHA-256 of its
    canonical body, then `:2`, `:3` for the next tries. It depends only on the
    package set and project, so every call, item, retry, redelivery and process
    with the same packages replays the same setup job."""
    return SETUP_KEY_PREFIX + hashlib.sha256(canonical_json(dict(setup_body))).hexdigest() + \
        ("" if n <= 1 else f":{n}")


def _setup_now(client: "Client", job: Job) -> Optional[Job]:
    """A submitted setup job as it is now: a replay is read again for its
    status (None: the server has forgotten it, 404); a read that keeps failing
    is raised, not guessed."""
    if not job.replayed:
        return job
    try:
        return client.get(job.id)
    except PogoroError as e:
        if e.status == 404:
            return None
        raise


# Statuses the coordinator requeues (the host was lost, or the job was
# preempted): the job runs again, so a setup job in one is still alive. They
# stay in TERMINAL_STATUSES for waits, which end on them.
_REQUEUED_STATUSES = frozenset({"lost", "preempted"})


def _setup_ended(job: Job) -> bool:
    """Whether a setup job has ended for good: succeeded, failed, cancelled (or
    another end the server does not requeue). Lost and preempted have not."""
    return job.done and job.status not in _REQUEUED_STATUSES


def _setup_alive(client: "Client", job: Job, stored: Optional[Callable[[], bool]] = None) -> bool:
    """Whether a setup job can still give its packages: queued, running,
    lost or preempted (the server requeues those two) or succeeded. Failed,
    cancelled (or another end without success) and 404 are not, nor (with
    `stored`) one that succeeded but whose packages are gone."""
    now = _setup_now(client, job)
    if now is None or (_setup_ended(now) and not now.succeeded):
        return False
    return not (now.succeeded and stored is not None and not stored())


class _Setups:
    """A client's GPU package setup lookups. Concurrent calls of one client that
    need the same package set share one lookup while it is in flight (then each
    later call asks again: the setup key replays the same job). A lookup that
    fails gives its error to the calls waiting on it, and is dropped. Setup
    jobs are never cancelled."""

    MAX_KEYS = 4096

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.inflight: Dict[str, "concurrent.futures.Future[Optional[str]]"] = {}
        # Caller keys of GPU bodies with packages: the package set, project and
        # body before its packages, what the reused-key resend needs (see recover).
        self.ready: "OrderedDict[str, Tuple[_gpu_setup.PackageSet, str, Dict[str, Any]]]" = OrderedDict()
        # Setup job id -> the ids of the earlier setup keys (:1 .. :n-1) of its
        # package set that were dead when it was sent: what an earlier submit
        # with a key may have waited for (see recover).
        self.passed: "OrderedDict[str, Tuple[str, ...]]" = OrderedDict()

    def remember(self, key: str, ps: "_gpu_setup.PackageSet", project: str, body: Dict[str, Any]) -> None:
        with self.lock:
            self.ready[key] = (ps, project, dict(body))
            self.ready.move_to_end(key)
            while len(self.ready) > self.MAX_KEYS:
                self.ready.popitem(last=False)

    def setup_for(self, client: "Client", ps: "_gpu_setup.PackageSet", project: str) -> str:
        """The setup job id the GPU job waits for, or "" when its packages are stored."""
        if client._artifacts_ready(project, ps.artifacts):
            return ""
        body = _gpu_setup.setup_job(ps, project)
        name = setup_idempotency_key(body)
        while True:
            with self.lock:
                fut = self.inflight.get(name)
                lead = fut is None
                if fut is None:
                    fut = self.inflight[name] = concurrent.futures.Future()
            if not lead:
                got = fut.result()  # that lookup's error is raised here too
                if got is not None:
                    return got
                continue  # that lookup was interrupted (Ctrl-C): make our own
            try:
                setup = self._find(client, ps, project, body)
            except BaseException as e:
                with self.lock:
                    self.inflight.pop(name, None)
                if isinstance(e, Exception):
                    fut.set_exception(e)
                else:
                    fut.set_result(None)
                raise
            with self.lock:
                self.inflight.pop(name, None)
            fut.set_result(setup)
            return setup

    def _find(self, client: "Client", ps: "_gpu_setup.PackageSet", project: str, body: Dict[str, Any]) -> str:
        last = ""
        passed: List[str] = []
        for n in range(1, MAX_SETUP_TRIES + 1):
            # Sent as the exact bytes its key is hashed from, so the Node, Rust and
            # Python SDKs share one setup job. A 5xx or connection error is retried
            # with the same key and body.
            job = client._submit(body, key=setup_idempotency_key(body, n), canonical=True)
            # One that succeeded but whose packages are gone (deleted, expired) is dead too.
            if _setup_alive(client, job, lambda: client._artifacts_ready(project, ps.artifacts)):
                with self.lock:  # before the lookup's waiters are given the id
                    self.passed[job.id] = tuple(passed)
                    self.passed.move_to_end(job.id)
                    while len(self.passed) > self.MAX_KEYS:
                        self.passed.popitem(last=False)
                return job.id
            last = job.id
            passed.append(job.id)
        raise PogoroError(0, "setup_failed", f"the package setup job for these packages failed or lost its output "
                          f"{MAX_SETUP_TRIES} times (the last was {last}; see its logs). Change the package set to "
                          "try again now, or retry after the idempotency window (24 hours), when these setup "
                          "keys expire.", {"job_id": last})

    def has(self, key: str) -> bool:
        with self.lock:
            return key in self.ready

    def recover(self, client: "Client", key: str, sent: Dict[str, Any], sent_setup: str = "",
                relay: Optional["_relay.Transfer"] = None) -> Optional[Tuple[Any, Any, str]]:
        """A keyed GPU submit with packages, `sent` (as built, before any relay
        fields), was answered `idempotency_key_reused`: the earlier submit with
        this key may have been built when the packages were in another state.
        Send that body, built the same way and so the same bytes, which
        replays that submit. Returns (data, headers, setup id), or None when
        nothing explains it or those bodies are reused too.

        Every body resent is `sent` with only its setup job changed: when
        `sent` is not the body remembered for this key (another call with the
        key, say without packages), nothing is resent.

        Sent with a setup job (`sent_setup`; the packages were gone): the body
        without one, then the bodies that waited for each earlier setup key of
        these packages that was dead when `sent_setup` was sent (at most 3
        POSTs). The key has a record, so these replay or are refused, and never
        make a job.

        Sent without one (the packages are stored): the body that waited for
        `pgr-setup:<sha256>`, then `:2`, `:3` (a dead one included: the earlier
        submit may have been sent before it died). Finding each takes a POST
        of its key; one that makes a job ends the lookup (the earlier submit cannot
        have waited for it), and that job is left to run like any setup job. A
        later key is tried only after one that ended (failed, cancelled,
        unknown or succeeded): this SDK sends `:n+1` only after `:n` has
        ended, never while it is queued, running, lost or preempted (the
        server requeues those two). Any error but the replay itself (a 429,
        408, key limit, failed status read) is raised, never read as "none"."""
        with self.lock:
            got = self.ready.get(key)
            passed = self.passed.get(sent_setup, ()) if sent_setup else ()
        if got is None:
            return None
        ps, project, pre = got
        if json.dumps(_gpu_setup.add_packages(pre, ps, project, sent_setup or None)) != json.dumps(sent):
            return None  # not the body remembered for this key
        if sent_setup:
            for setup in ("",) + passed[:MAX_SETUP_TRIES - 1]:
                done = self._resend(client, key, relay, _gpu_setup.add_packages(pre, ps, project, setup or None), setup)
                if done is not None:
                    return done
            return None
        setup_body = _gpu_setup.setup_job(ps, project)
        for n in range(1, MAX_SETUP_TRIES + 1):
            job = client._submit(setup_body, key=setup_idempotency_key(setup_body, n), canonical=True)
            if not job.replayed:
                return None  # there was none (the one just sent is not cancelled either)
            # Even a dead one: the earlier submit may have been sent before it died.
            done = self._resend(client, key, relay, _gpu_setup.add_packages(pre, ps, project, job.id), job.id)
            if done is not None:
                return done
            now = _setup_now(client, job)
            if now is not None and not _setup_ended(now):
                return None  # queued, running, lost or preempted: nobody went on to the next key
        return None

    @staticmethod
    def _resend(client: "Client", key: str, relay: Optional["_relay.Transfer"], body: Dict[str, Any],
                setup: str) -> Optional[Tuple[Any, Any, str]]:
        if relay is not None:
            try:
                body = relay.attach(client, body)
            except _relay.RelayError:
                return None
        try:
            data, headers = client._exchange("POST", "/jobs", body, idempotency_key=key)
        except IdempotencyKeyReused:
            return None
        return data, headers, setup


def _is_cpu_job(job: Job) -> bool:
    """Whether a job answer is a CPU job (the same rule as the Rust SDK). A GPU
    job's class always starts with `gpu.` (the server's classes can grow, so
    not a fixed list); an empty class is a job sized by CPUs and RAM, which
    its CPUs then show. An answer with neither is not called a CPU job."""
    job_class = str(job.job_class or "")
    if not job_class:
        return job.cpu > 0
    return not job_class.startswith("gpu.")


def fallback_idempotency_key(key: str) -> str:
    """No longer used by the SDK: the CPU fallback is sent under the GPU
    submit's own key (a refused submit stores nothing). Kept for callers of
    0.5.0."""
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
