"""Run Python functions as Pogoro jobs, inline from your code.

    from pogoro import Client
    from pogoro.remote import configure, remote

    configure(Client())  # PGR_API_KEY, or the login saved by `pgr login`

    @remote(cpu=2)
    def square(x):
        return x * x

    square(7)            # runs as a job, returns 49
    square.local(7)      # runs here

How it works: the function and its arguments are uploaded as a job input
artifact, a small bootstrap runs them in a `python:X.Y-slim` image matching
your interpreter, and the result comes back as an output artifact.

* Results are JSON by default (tuples come back as lists). `result="pickle"`
  returns any picklable value, but ONLY with `trust_hosts=True`: unpickling
  runs code, and the host that runs the job can write any pickle it likes, so
  a pickle result gives that host code execution on YOUR machine. The pickle
  is HMAC-SHA256 signed with a per-call key passed to the job as a project
  secret; the job (and so the host) can read that key, so the signature only
  protects against tampering in storage or transit, never against the host.
  The secret is deleted when the call finishes.
* Without extras, the function is shipped as source: it must be a plain
  top-level function that does its imports inside its body, and its arguments
  must be JSON. `pip install 'pogoro[remote]'` adds cloudpickle, which ships
  closures and arbitrary arguments; the job installs the same cloudpickle
  version from PyPI when it starts (GPU jobs need an image that has it).
* The job's Python minor version must match yours, or the call fails fast with
  `python_version_mismatch`.

* Each call leaves two artifacts in the project (its payload and its result);
  the API has no artifact delete yet, and every call reads the project's
  artifact list once to find its result, so a project used for very many
  calls gets slower to search. Use a separate project for bulk calls.

WARNING: your code and arguments run on third-party hosts. Never pass secrets
as arguments; use project secrets. A pogoro Client cannot be pickled, so it
never travels to a job inside a closure or an argument: make one with
`pogoro.Client()` inside the function if the job needs one (with a key from a
project secret).
"""

from __future__ import annotations

import ast
import base64
import functools
import hashlib
import hmac
import inspect
import json
import pickle
import re
import secrets
import sys
import textwrap
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .models import Job
from .client import (Client, IdempotencyKeyReused, PogoroError, WaitTimeout, _fallback_size, _gpu_possible,
                     _gpu_refused, _refuse_cpu, gpu_mode, new_idempotency_key)
from . import cuda_libs as _cuda_libs
from .runtimes import GPU_CLASSES, RUNTIMES, build_job
from . import packages as _packages
from . import auto as _auto
from .uploads import job_input

# Options of a remote call that are not job submit fields.
_CALL_KEYS = ("result", "serializer", "image", "runtime", "packages", "gpu", "timeout", "client", "project_id",
              "trust_hosts", "resources", "on_estimate", "data_bytes", "gpu_enabled", "emulate_gpu")


def _pkg_name(spec: str) -> str:
    return re.split(r"[<>=!~\[; @]", spec.strip(), maxsplit=1)[0].lower().replace("_", "-")

__all__ = ["RemoteError", "RemoteFunction", "configure", "remote", "run", "python_version", "PAYLOAD_VERSION"]

PAYLOAD_VERSION = 1
INPUT_PATH = "/work/in/payload.json"
OUTPUT_PATH = "/work/out/result.json"
RESULT_MODES = ("json", "pickle")
# The largest result read back (the host writes it, so it is capped).
MAX_RESULT_BYTES = 1 << 30
SERIALIZERS = ("auto", "source", "cloudpickle")

# The bootstrap always exits 0 after writing a result so the output is uploaded;
# the result envelope says whether the call worked.
BOOTSTRAP = r'''
import base64, hmac, json, os, pickle, sys, traceback
P = json.load(open(%r))
def emit(o):
    os.makedirs(os.path.dirname(%r), exist_ok=True)
    with open(%r, "w") as f:
        json.dump(o, f)
have = "%%d.%%d" %% sys.version_info[:2]
if P.get("v") != %d:
    emit({"ok": False, "error": {"code": "payload_version_unsupported", "message": "payload version %%r" %% P.get("v")}}); sys.exit(0)
if P["python"] != have:
    emit({"ok": False, "error": {"code": "python_version_mismatch", "message": "the job runs Python %%s but the caller uses Python %%s" %% (have, P["python"])}}); sys.exit(0)
try:
    if P["mode"] == "source":
        g = {"__name__": "__pgr_remote__"}
        exec(compile(P["source"], "<pgr-remote>", "exec"), g)
        f, a, k = g[P["name"]], P["args"], P["kwargs"]
    else:
        import cloudpickle
        f, a, k = pickle.loads(base64.b64decode(P["pickled"]))
    v = f(*a, **k)
except BaseException as e:
    emit({"ok": False, "error": {"code": "remote_exception", "type": type(e).__name__, "message": str(e)[:4000], "traceback": traceback.format_exc()[-8000:]}}); sys.exit(0)
if P["result"] == "pickle":
    raw = pickle.dumps(v)
    key = os.environ.get(P["key_env"], "").encode()
    emit({"ok": True, "pickle": base64.b64encode(raw).decode(), "mac": hmac.new(key, raw, "sha256").hexdigest()})
else:
    try:
        emit({"ok": True, "value": json.loads(json.dumps(v))})
    except (TypeError, ValueError) as e:
        emit({"ok": False, "error": {"code": "result_not_json", "message": "the result is not JSON (%%s); use result=\"pickle\"" %% e}})
''' % (INPUT_PATH, OUTPUT_PATH, OUTPUT_PATH, PAYLOAD_VERSION)


class RemoteError(PogoroError):
    """A remote call failed. `code` is one of python_version_mismatch, remote_exception,
    result_not_json, result_missing, result_mac_invalid, remote_unsupported_function,
    cloudpickle_missing, not_configured, job_failed, payload_version_unsupported."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(0, code, message, details)
        self.remote_type = (details or {}).get("type", "")
        self.remote_traceback = (details or {}).get("traceback", "")


def python_version() -> str:
    return "%d.%d" % sys.version_info[:2]


_defaults: Dict[str, Any] = {"client": None, "project_id": None}


def configure(client: Optional[Client] = None, *, project_id: Optional[str] = None) -> None:
    """Set the Client (and optionally the project) remote calls use by default."""
    _defaults["client"] = client
    _defaults["project_id"] = project_id


def _cloudpickle() -> Any:
    try:
        import cloudpickle  # noqa: F401  (optional extra)
    except ImportError:
        raise RemoteError("cloudpickle_missing",
                          "this function needs cloudpickle: pip install 'pogoro[remote]'") from None
    return cloudpickle


def _function_source(fn: Callable[..., Any]) -> str:
    """Top-level function source with its decorators removed."""
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError) as e:
        raise RemoteError("remote_unsupported_function", f"cannot read the source of {fn!r}: {e}") from None
    tree = ast.parse(src)
    node = tree.body[0] if tree.body else None
    if not isinstance(node, ast.FunctionDef) or node.name != fn.__name__:
        raise RemoteError("remote_unsupported_function", f"{fn.__qualname__} is not a plain def")
    node.decorator_list = []
    return ast.unparse(node) + "\n"


def _source_supported(fn: Callable[..., Any]) -> Optional[str]:
    if not inspect.isfunction(fn) or fn.__name__ == "<lambda>":
        return "only plain def functions can be shipped as source"
    if fn.__code__.co_freevars:
        return "closures cannot be shipped as source"
    if "<locals>" in fn.__qualname__:
        return "nested functions cannot be shipped as source"
    if inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn):
        return "async and generator functions cannot run remotely"
    return None


def build_payload(fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any], *, result: str = "json",
                  serializer: str = "auto", key_env: str = "") -> bytes:
    """The job input for one call. Exposed for tests and for inspecting what is uploaded."""
    if result not in RESULT_MODES:
        raise ValueError(f"result must be one of {RESULT_MODES}")
    if serializer not in SERIALIZERS:
        raise ValueError(f"serializer must be one of {SERIALIZERS}")
    fn = getattr(fn, "__wrapped__", fn)
    body: Dict[str, Any] = {"v": PAYLOAD_VERSION, "python": python_version(), "result": result, "key_env": key_env}
    problem = _source_supported(fn)
    use_source = serializer == "source" or (serializer == "auto" and problem is None)
    if use_source:
        if problem:
            raise RemoteError("remote_unsupported_function", f"{problem}; install 'pogoro[remote]' and use serializer=\"cloudpickle\"")
        try:
            json_args = json.loads(json.dumps([list(args), kwargs]))
        except (TypeError, ValueError):
            if serializer == "source":
                raise RemoteError("remote_unsupported_function", "arguments must be JSON when shipped as source") from None
            use_source = False
        else:
            body.update(mode="source", name=fn.__name__, source=_function_source(fn), args=json_args[0], kwargs=json_args[1])
    if not use_source:
        body.update(mode="cloudpickle", pickled=base64.b64encode(_pickle_call(fn, args, kwargs)).decode())
    return json.dumps(body).encode()


def _pickle_call(fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bytes:
    """cloudpickle of (fn, args, kwargs). Your own modules (not installed
    packages, so the job could not import them) are pickled by value."""
    cp = _cloudpickle()
    call = (fn, tuple(args), dict(kwargs))
    data: bytes = cp.dumps(call)
    already = set(getattr(cp, "list_registry_pickle_by_value", set)())
    local = [sys.modules[m] for m in _packages.local_modules(_packages.modules_in_pickle(data)) if m not in already]
    if not local or not hasattr(cp, "register_pickle_by_value"):
        return data
    for mod in local:
        cp.register_pickle_by_value(mod)
    try:
        return bytes(cp.dumps(call))
    finally:
        for mod in local:
            cp.unregister_pickle_by_value(mod)


def check_image(image: str) -> None:
    """Fail before submitting when a python:X.Y image cannot match this interpreter."""
    m = re.match(r"^(?:.*/)?python:(\d+\.\d+)(?:[.\-:@]|$)", image)
    if m and m.group(1) != python_version():
        raise RemoteError("python_version_mismatch",
                          f"image {image} runs Python {m.group(1)} but this interpreter is Python {python_version()}")


def decode_result(raw: bytes, *, result: str, key: str = "", trust_hosts: bool = False) -> Any:
    """Verify and decode a result envelope written by the bootstrap. A pickle
    result is refused unless trust_hosts=True (unpickling host output runs code)."""
    try:
        env = json.loads(raw)
    except ValueError:
        raise RemoteError("result_missing", "the job wrote an unreadable result") from None
    if not isinstance(env, dict):
        raise RemoteError("result_missing", "the job wrote an unreadable result")
    if not env.get("ok"):
        raw_err = env.get("error")
        err: Dict[str, Any] = raw_err if isinstance(raw_err, dict) else {}
        code = str(err.get("code") or "remote_exception")
        msg = str(err.get("message") or "the remote call failed")
        if err.get("type"):
            msg = f"{err['type']}: {msg}"
        raise RemoteError(code, msg, err)
    if result == "pickle":
        if not trust_hosts:
            raise RemoteError("pickle_requires_trust_hosts",
                              "refusing to unpickle a host-produced result; pass trust_hosts=True only if you trust every host")
        try:
            data = base64.b64decode(env["pickle"], validate=True)
            mac = str(env["mac"])
        except (KeyError, ValueError, TypeError):
            raise RemoteError("result_mac_invalid", "the pickled result is malformed") from None
        want = hmac.new(key.encode(), data, hashlib.sha256).hexdigest()
        # The job can read the key, so this MAC only rules out storage/transit
        # tampering; the executing host is trusted because trust_hosts=True.
        if not key or not hmac.compare_digest(want, mac):
            raise RemoteError("result_mac_invalid", "the pickled result failed HMAC verification")
        return pickle.loads(data)  # noqa: S301 - caller opted in with trust_hosts=True
    if "value" not in env:
        raise RemoteError("result_missing", "the result has no value")
    return env["value"]


class _Call:
    """One remote call's plan. Shared by the sync and async paths."""

    def __init__(self, client: Client, project_id: str, fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any], opts: Dict[str, Any]):
        self.client, self.project_id = client, project_id
        for name in ("parts", "idempotency_key"):
            # Each call uploads its own input, so neither can apply to a call.
            if opts.get(name) is not None:
                raise ValueError(f"{name}= does not apply to a remote function; use Client.run")
        self.result = opts.get("result", "json")
        self.trust_hosts = bool(opts.get("trust_hosts", False))
        check_result_mode(self.result, self.trust_hosts)
        self.tag = secrets.token_hex(8)
        self.key = secrets.token_hex(32) if self.result == "pickle" else ""
        self.key_env = f"PGR_REMOTE_KEY_{self.tag.upper()}" if self.key else ""
        self.payload = build_payload(fn, args, kwargs, result=self.result,
                                     serializer=opts.get("serializer", "auto"), key_env=self.key_env)
        self.timeout = float(opts.get("timeout", 600.0))
        job_options = {k: v for k, v in opts.items()
                       if k not in _CALL_KEYS and v is not None}
        if "job_class" in job_options:
            job_options["class"] = job_options.pop("job_class")
        image, runtime, installer = opts.get("image"), opts.get("runtime"), None
        gpu = opts.get("gpu")
        packages = self._packages(fn, opts.get("packages"), image, runtime, gpu, opts)
        info: Optional[Dict[str, Any]] = None
        plan: Optional[_auto.AutoPlan] = None
        if opts.get("resources") is not None:
            if opts.get("resources") != "auto":
                raise ValueError("resources must be 'auto' (or left out to size the job yourself)")
            info = client.job_size()
            plan, image, runtime, gpu, packages = _auto_remote(fn, info, job_options, image, runtime, gpu, packages,
                                                               int(opts.get("data_bytes") or 0))
        accel = gpu_mode(getattr(client, "gpu_enabled", False), opts.get("gpu_enabled"),
                         bool(opts.get("emulate_gpu")), gpu, job_options)
        self.fallback = ""
        self._cpu_build = None
        # The CUDA libraries the function uses: refused on CPUs when they need a
        # GPU; installed for a GPU job, with its packages, by a setup job.
        self.libs = _cuda_libs.detect("python", {getattr(fn, "__name__", "fn") + ".py": _source(fn)}, packages)
        self.own_image = image is not None
        if accel == "auto":
            info = info if info is not None else client.job_size()
            if _gpu_possible(info, None, runtime, image, job_options):
                accel = "gpu"
                cpu_opts = _fallback_size(dict(job_options), info)

                def cpu_build() -> Tuple[str, List[str], Dict[str, Any]]:
                    _refuse_cpu(self.libs)
                    return self._build(fn_mode, None if runtime in ("cuda", "pytorch") else runtime,
                                       image, list(packages), None, cpu_opts, "cpu")
                self._cpu_build = cpu_build
            else:
                accel = "cpu"
                self.fallback = "no GPU fits this call"
        if accel == "cpu":
            _refuse_cpu(self.libs)
            job_options = _fallback_size(job_options, info if info is not None else client.job_size())
            if runtime in ("cuda", "pytorch"):
                runtime = None
        fn_mode = json.loads(self.payload)["mode"]
        self.image, self.command, self.job_options = self._build(fn_mode, runtime, image, packages,
                                                                 True if accel == "gpu" and not gpu else gpu,
                                                                 job_options, accel if accel == "cpu" else None)
        if plan is not None and info is not None:
            timeout_s = int(self.job_options.get("timeout_s") or 3600)
            cls = str(self.job_options.get("class") or "")
            plan.estimate = _auto.estimate(info, job_class=cls, timeout_s=timeout_s) if cls else _auto.estimate(
                info, cpu=int(self.job_options.get("cpu") or 1), ram_mb=int(self.job_options.get("ram_mb") or 2048),
                timeout_s=timeout_s)
            plan.submit = {"runtime": runtime, "image": self.image, "body": dict(self.job_options)}
            Client._confirm_estimate(plan, opts.get("on_estimate"))
        self.in_name = f"pgr-remote-{self.tag}"
        self.out_name = f"pgr-remote-{self.tag}-result"
        self.job_id = ""
        self.setup_job = ""
        # One key for the call's job, used by the GPU job and a CPU fallback alike,
        # so a retried submit is never a second job. (A setup job's key comes from
        # its package set: see Client._with_packages.)
        self.submit_key = new_idempotency_key()

    def _packages(self, fn: Callable[..., Any], packages: Any, image: Optional[str], runtime: Optional[str], gpu: Any,
                  opts: Dict[str, Any]) -> List[str]:
        """`packages=` as a list. "auto" pins what the call uses: the modules its
        source imports and, for a cloudpickle call, the modules the pickle names."""
        if not isinstance(packages, str):
            return list(packages or [])
        if packages != _packages.AUTO:
            return _packages.resolve(packages) or []
        body = json.loads(self.payload)
        if body["mode"] == "source":
            mods = _packages.modules_in_source(body["source"])
        else:
            mods = _packages.modules_in_source(_source(fn)) + \
                _packages.modules_in_pickle(base64.b64decode(body["pickled"]))
        if image is None and runtime is None and (gpu or opts.get("gpu_enabled") or opts.get("emulate_gpu")):
            runtime = "pytorch"
        if image is None and runtime in RUNTIMES:
            image = RUNTIMES[runtime].image
        return _packages.for_modules(mods, skip=_cuda_libs.image_packages(image) if image else ())

    def _build(self, fn_mode: str, runtime: Optional[str], image: Optional[str], packages: Sequence[str], gpu: Any,
               job_options: Dict[str, Any], accel: Optional[str]) -> Tuple[str, List[str], Dict[str, Any]]:
        installer = None
        packages = list(packages)
        if image is None and runtime is None and not gpu and accel != "cpu":
            image = f"python:{python_version()}-slim"
        if image is not None:
            installer = "pip"
        if fn_mode == "cloudpickle" and runtime != "cuda" \
                and job_options.get("network") in (None, "egress-allowlist") and not any(
                _pkg_name(p) == "cloudpickle" for p in packages):
            # The job needs the same cloudpickle to load what this one wrote.
            packages.append("cloudpickle==" + _cloudpickle().__version__)
        # A GPU job gets its packages from a setup job when it starts (see start).
        self.gpu_packages = []
        built = build_job(["python", "-c", BOOTSTRAP], runtime=runtime, image=image, packages=None, gpu=gpu,
                          installer=installer, options=dict(job_options), emulate_gpu=accel == "cpu")
        if built[2].get("class") in GPU_CLASSES:
            self.gpu_packages = packages
        elif packages:
            built = build_job(["python", "-c", BOOTSTRAP], runtime=runtime, image=image, packages=packages, gpu=gpu,
                              installer=installer, options=dict(job_options), emulate_gpu=accel == "cpu")
        check_image(built[0])
        return built

    def _submit(self, body: Dict[str, Any]) -> str:
        """Submit the call's job; a GPU job gets its packages ready first."""
        if body.get("class") in GPU_CLASSES:
            full = dict(body, image=self.image, command=self.command)
            ready, self.setup_job = self.client._with_packages(full, self.gpu_packages, self.libs,
                                                                self.image if self.own_image else None,
                                                                self.submit_key)
            if self.setup_job or ready is not full:
                return self.client._submit(ready, self.setup_job, key=self.submit_key).id
        return self.client.run(self.image, self.command, idempotency_key=self.submit_key, **body).id

    def start(self) -> str:
        self.client.upload_artifact(self.project_id, self.in_name, self.payload)
        body = dict(self.job_options)
        body.update(project_id=self.project_id,
                    inputs=[job_input(self.in_name, INPUT_PATH, self.payload)],
                    outputs=[{"path": OUTPUT_PATH, "artifact": self.out_name}])
        if self.key:
            self.client.put_secret(self.project_id, self.key_env, self.key)
            body["secrets"] = list(body.get("secrets") or []) + [self.key_env]
        try:
            self.job_id = self._submit(body)
        except PogoroError as e:
            reused = isinstance(e, IdempotencyKeyReused)
            if self._cpu_build is None or not (reused or _gpu_refused(e)):
                raise
            # A setup job is never cancelled: its package cache is reused.
            self.setup_job = ""
            # The GPU submit was refused, so nothing ran: run the call on CPUs
            # instead, under the same key (a refused submit stores nothing).
            self.image, self.command, self.job_options = self._cpu_build()
            self.fallback = f"the GPU job was refused ({e.message})"
            body = dict(self.job_options)
            body.update(project_id=self.project_id,
                        inputs=[job_input(self.in_name, INPUT_PATH, self.payload)],
                        outputs=[{"path": OUTPUT_PATH, "artifact": self.out_name}])
            if self.key:
                body["secrets"] = list(body.get("secrets") or []) + [self.key_env]
            try:
                self.job_id = self.client.run(self.image, self.command, idempotency_key=self.submit_key, **body).id
            except IdempotencyKeyReused:
                raise e from None
        return self.job_id

    def finish(self, job: Job) -> Any:
        found = self.client._artifact(self.project_id, self.out_name)
        art = None if found is None else str(found["id"])
        if art is None:
            if job.status != "succeeded":
                raise RemoteError("job_failed", f"job {job.id} ended {job.status}"
                                  + (f": {job.failure_reason}" if job.failure_reason else ""),
                                  {"job_id": job.id, "status": job.status})
            raise RemoteError("result_missing", f"job {job.id} wrote no result", {"job_id": job.id})
        assert found is not None
        if int(found.get("size_bytes") or 0) > MAX_RESULT_BYTES:
            raise RemoteError("result_too_large", f"job {job.id} wrote a result larger than {MAX_RESULT_BYTES} bytes",
                              {"job_id": job.id, "size_bytes": found.get("size_bytes")})
        try:
            raw = self.client.download_artifact(art, max_bytes=MAX_RESULT_BYTES)
        except PogoroError as e:
            if e.code != "response_too_large":
                raise
            raise RemoteError("result_too_large", f"job {job.id} wrote a result larger than {MAX_RESULT_BYTES} bytes",
                              {"job_id": job.id}) from None
        return decode_result(raw, result=self.result, key=self.key, trust_hosts=self.trust_hosts)

    def abort(self) -> None:
        """Cancel the job after a timeout or interrupt so it stops running and billing."""
        if self.job_id:
            try:
                self.client.cancel(self.job_id)
            except PogoroError:
                pass

    def cleanup(self) -> None:
        if self.key:
            try:
                self.client.delete_secret(self.project_id, self.key_env)
            except PogoroError:
                pass


def _source(fn: Callable[..., Any]) -> str:
    try:
        return textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return ""


def _auto_remote(fn: Callable[..., Any], info: Dict[str, Any], job_options: Dict[str, Any], image: Optional[str],
                 runtime: Optional[str], gpu: Any, packages: List[str], data_bytes: int
                 ) -> Tuple[_auto.AutoPlan, Optional[str], Optional[str], Any, List[str]]:
    """Apply the Auto rules to a remote call. The function's own source is what
    Auto reads. A python pick keeps the interpreter-matched image; a data-science
    pick adds its packages there instead of switching image."""
    try:
        source = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        source = ""
    explicit_size = job_options.get("cpu") is not None or job_options.get("ram_mb") is not None
    sizing_fixed = bool(gpu) or job_options.get("class") is not None
    installs = bool(packages) or job_options.get("network") not in (None, "none")
    classes = [] if (sizing_fixed or explicit_size) else list(info.get("gpu_classes") or [])
    plan = _auto.infer("python", texts={getattr(fn, "__name__", "fn") + ".py": source}, packages=packages,
                       installs=installs, data_bytes=data_bytes, default_runtime="python", bounds=info,
                       gpu_classes=classes)
    if explicit_size or sizing_fixed:
        plan.problems = [p for p in plan.problems if p != _auto.PROBLEM_GPU_UNPRICED]
    if not sizing_fixed:
        if plan.job_class and not explicit_size:
            gpu = plan.job_class
        else:
            if job_options.get("cpu") is None:
                job_options["cpu"] = plan.cpu
            if job_options.get("ram_mb") is None:
                job_options["ram_mb"] = plan.ram_mb
    if image is None and runtime is None:
        if plan.runtime == _auto.RUNTIME_PYTORCH and not gpu:
            runtime = "pytorch"
        elif plan.runtime == _auto.RUNTIME_DATASCIENCE:
            have = {_pkg_name(p) for p in packages}
            packages = packages + [p for p in plan.install if _pkg_name(p) not in have]
    return plan, image, runtime, gpu, packages


def check_result_mode(result: str, trust_hosts: bool) -> None:
    if result not in RESULT_MODES:
        raise ValueError(f"result must be one of {RESULT_MODES}")
    if result == "pickle" and not trust_hosts:
        raise RemoteError("pickle_requires_trust_hosts",
                          'result="pickle" lets the host run code on this machine; '
                          "pass trust_hosts=True only if you trust every host")


def _resolve(opts: Dict[str, Any]) -> Tuple[Client, str]:
    client = opts.get("client") or _defaults["client"]
    if client is None:
        from . import default_client
        try:
            client = default_client()
        except PogoroError as e:
            raise RemoteError("not_configured", e.message + "; or call pogoro.remote.configure(Client(...))") from None
    inner = getattr(client, "_c", client)  # accept an AsyncClient too
    project_id = opts.get("project_id") or _defaults["project_id"] or inner.default_project_id()
    return inner, project_id


def _run_with(fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any], opts: Dict[str, Any]) -> Any:
    client, project_id = _resolve(opts)
    call = _Call(client, project_id, fn, args, kwargs, opts)
    try:
        try:
            job = client.wait(call.start(), timeout=call.timeout)
        except BaseException as e:
            # Cancel on the deadline, an interrupt or an unexpected failure; a
            # 401/403/404 means this client cannot reach the job at all.
            if isinstance(e, WaitTimeout) or not isinstance(e, PogoroError):
                call.abort()
            raise
        return call.finish(job)
    finally:
        call.cleanup()


class RemoteFunction:
    """A function wrapped by @remote. Calling it runs it as a job; `.local` runs it here."""

    def __init__(self, fn: Callable[..., Any], opts: Dict[str, Any]):
        functools.update_wrapper(self, fn)
        self.__wrapped__ = fn
        self.options = dict(opts)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _run_with(self.__wrapped__, args, kwargs, self.options)

    def local(self, *args: Any, **kwargs: Any) -> Any:
        return self.__wrapped__(*args, **kwargs)

    def run_many(self, items: Iterable[Any], *, parallel: int = 4, keep_going: bool = False) -> List[Any]:
        """Call the function once per item, as separate jobs, `parallel` at a
        time, and return the results in order. An item is one argument, or a
        tuple of arguments. An error is raised after the calls already running
        finish, or, with `keep_going=True`, put in its place."""
        import concurrent.futures
        if parallel < 1:
            raise ValueError("parallel must be at least 1")
        calls = [a if isinstance(a, tuple) else (a,) for a in items]
        if not calls:
            return []

        def one(args: Tuple[Any, ...]) -> Any:
            try:
                return _run_with(self.__wrapped__, args, {}, self.options)
            except Exception as e:  # noqa: BLE001
                if keep_going:
                    return e
                raise
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(parallel, len(calls))) as pool:
            return list(pool.map(one, calls))

    async def aio(self, *args: Any, **kwargs: Any) -> Any:
        from .aio import run_remote
        return await run_remote(self.__wrapped__, args, kwargs, self.options)


def remote(fn: Optional[Callable[..., Any]] = None, *, cpu: Optional[int] = None, job_class: Optional[str] = None,
           ram_mb: Optional[int] = None, image: Optional[str] = None, runtime: Optional[str] = None,
           packages: Union[Sequence[str], str, None] = None, gpu: Any = None, result: str = "json",
           serializer: str = "auto", timeout: float = 600.0, client: Optional[Client] = None,
           project_id: Optional[str] = None, trust_hosts: bool = False, gpu_enabled: Optional[bool] = None,
           emulate_gpu: bool = False, **job_options: Any) -> Any:
    """Decorator: `@remote` or `@remote(cpu=2, packages=["numpy"])`, `@remote(gpu=True)`.

    The job runs in `python:X.Y-slim` for this interpreter unless `runtime=` or
    `image=` says otherwise; `gpu=True` picks the `pytorch` runtime. `packages`
    are pip-installed when the job starts (a GPU job gets them from a setup
    job). `packages="auto"` installs the packages the function uses, at the
    versions installed here (see `pogoro.packages`); a requirements*.txt,
    pyproject.toml, pylock.toml or uv.lock path installs what that file lists.
    `gpu_enabled=True` runs GPU code on a GPU when one fits and on
    CPUs through the CUDA fallback otherwise; `emulate_gpu=True` always uses
    the fallback.
    Extra keyword arguments are SubmitJobRequest fields (env, ...).
    UNSAFE: result="pickle" requires trust_hosts=True, because the host that
    runs the job can make the unpickle run arbitrary code on this machine."""
    check_result_mode(result, trust_hosts)
    if serializer not in SERIALIZERS:
        raise ValueError(f"serializer must be one of {SERIALIZERS}")
    if cpu is not None and job_class is not None:
        raise ValueError("pass cpu or job_class, not both")
    if image is not None and runtime is not None:
        raise ValueError("pass image or runtime, not both")
    opts = dict(job_options, cpu=cpu, job_class=job_class, ram_mb=ram_mb, image=image, runtime=runtime,
                packages=packages if isinstance(packages, str) else (list(packages) if packages else None), gpu=gpu, result=result,
                serializer=serializer, timeout=timeout, client=client, project_id=project_id,
                trust_hosts=trust_hosts, gpu_enabled=gpu_enabled, emulate_gpu=emulate_gpu)
    if fn is not None:
        return RemoteFunction(fn, opts)
    return lambda f: RemoteFunction(f, opts)


def run(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run `fn(*args, **kwargs)` as a job and return its result. A @remote function
    keeps its options; a plain function runs with the defaults."""
    if isinstance(fn, RemoteFunction):
        return fn(*args, **kwargs)
    return _run_with(fn, args, kwargs, {"result": "json", "serializer": "auto"})
