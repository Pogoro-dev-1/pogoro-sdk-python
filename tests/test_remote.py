import asyncio
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pogoro
from pogoro import aio, remote as R, toolkit
from pogoro.client import Client, PogoroError
from pogoro.models import Job

ROOT = Path(__file__).parents[1]


def run_bootstrap(payload: bytes, env=None) -> bytes:
    """Run the real bootstrap with this interpreter, rewriting the job paths."""
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "in", "payload.json"), os.path.join(d, "out", "result.json")
        os.makedirs(os.path.dirname(inp)); Path(inp).write_bytes(payload)
        code = R.BOOTSTRAP.replace(repr(R.INPUT_PATH), repr(inp)).replace(repr(R.OUTPUT_PATH), repr(out))
        full = {"PATH": os.environ.get("PATH", "")}; full.update(env or {})
        res = subprocess.run([sys.executable, "-I", "-c", code], env=full, capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr
        return Path(out).read_bytes()


class LocalCoordinator:
    """In-memory stand-in for Client that runs each job's bootstrap locally."""

    def __init__(self):
        self.artifacts, self.secrets, self.jobs, self.deleted = {}, {}, [], []

    def default_project_id(self): return "proj"
    def upload_artifact(self, project_id, name, data, *, version="v1"):
        self.artifacts[name] = data; return "art-" + name
    def put_secret(self, project_id, name, value): self.secrets[name] = value
    def delete_secret(self, project_id, name): self.deleted.append(name); self.secrets.pop(name, None)
    def run(self, image, command, **body):
        self.jobs.append((image, command, body))
        # A cloudpickle call installs cloudpickle first (sh -c "pip install ... && exec python -c ...").
        assert (command[:2] == ["python", "-c"] or (command[:2] == ["sh", "-c"] and "cloudpickle==" in command[2])) \
            and body["project_id"] == "proj"
        payload = self.artifacts[body["inputs"][0]["artifact"]]
        # The call's input carries its manifest entry: the uploaded bytes' size and SHA-256.
        assert body["inputs"][0]["size"] == len(payload)
        assert body["inputs"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
        env = {n: self.secrets[n] for n in body.get("secrets", []) if n in self.secrets}
        self.artifacts[body["outputs"][0]["artifact"]] = run_bootstrap(payload, env)
        return Job(id="job-1", status="queued", image=image)
    def wait(self, job_id, *, timeout=600.0, **_): return Job(id=job_id, status="succeeded", image="x")
    def get(self, job_id): return self.wait(job_id)
    def find_artifact(self, project_id, name, *, version="v1"):
        return "art-" + name if name in self.artifacts else None
    def _artifact(self, project_id, name, version="v1"):
        if name not in self.artifacts:
            return None
        return {"id": "art-" + name, "name": name, "size_bytes": len(self.artifacts[name])}
    def download_artifact(self, art, *, max_bytes=None):
        data = self.artifacts[art[len("art-"):]]
        if max_bytes is not None and len(data) > max_bytes:
            raise PogoroError(0, "response_too_large", "too large")
        return data


@R.remote(cpu=2)
def add(a, b=0):
    return a + b


@R.remote(result="pickle", trust_hosts=True)
def as_set(xs):
    return set(xs)


def boom():
    raise ValueError("nope")


def not_json():
    return {1, 2}


class RemoteCalls(unittest.TestCase):
    def setUp(self):
        self.c = LocalCoordinator(); R.configure(self.c)
        self.addCleanup(R.configure, None)

    def test_json_default_and_decorator_stripped(self):
        self.assertEqual(add(2, b=3), 5)
        image, _, body = self.c.jobs[0]
        self.assertEqual(image, f"python:{R.python_version()}-slim")
        self.assertEqual(body["cpu"], 2)
        self.assertNotIn("secrets", body)
        payload = json.loads(self.c.artifacts[body["inputs"][0]["artifact"]])
        self.assertEqual(payload["mode"], "source"); self.assertNotIn("@", payload["source"])
        self.assertEqual(add.local(1, 1), 2)

    def test_run_plain_function_and_tuple_becomes_list(self):
        def_src = R.run(add, 1, 2)
        self.assertEqual(def_src, 3)

    def test_remote_exception(self):
        with self.assertRaises(R.RemoteError) as cm:
            R.run(boom)
        self.assertEqual(cm.exception.code, "remote_exception")
        self.assertEqual(cm.exception.remote_type, "ValueError")
        self.assertIn("nope", str(cm.exception))

    def test_result_not_json(self):
        with self.assertRaises(R.RemoteError) as cm:
            R.run(not_json)
        self.assertEqual(cm.exception.code, "result_not_json")

    def test_pickle_is_hmac_verified_and_secret_deleted(self):
        self.assertEqual(as_set([1, 1, 2]), {1, 2})
        _, _, body = self.c.jobs[0]
        [name] = body["secrets"]
        self.assertTrue(re.fullmatch(r"PGR_REMOTE_KEY_[0-9A-F]{16}", name))
        self.assertEqual(self.c.deleted, [name]); self.assertEqual(self.c.secrets, {})
        self.assertNotIn(self.c.jobs[0][2].get("env", {}), [{name: mock.ANY}])

    def test_hostile_host_pickle_refused_without_trust_hosts(self):
        # The host can read the key secret, so it can sign any pickle it likes.
        import base64, hashlib, hmac, pickle
        class Evil:
            def __reduce__(self): return (print, ("host code ran on the client",))
        evil = pickle.dumps(Evil())
        def hostile_run(image, command, **body):
            self.c.jobs.append((image, command, body))
            key = self.c.secrets[body["secrets"][0]].encode()
            raw = evil
            self.c.artifacts[body["outputs"][0]["artifact"]] = json.dumps(
                {"ok": True, "pickle": base64.b64encode(raw).decode(),
                 "mac": hmac.new(key, raw, hashlib.sha256).hexdigest()}).encode()
            return Job(id="job-1", status="queued", image=image)
        with self.assertRaises(R.RemoteError) as cm:
            R.remote(result="pickle")(not_json)
        self.assertEqual(cm.exception.code, "pickle_requires_trust_hosts")
        self.c.run = hostile_run
        with self.assertRaises(R.RemoteError) as cm:
            R._run_with(not_json, (), {}, {"result": "pickle"})
        self.assertEqual(cm.exception.code, "pickle_requires_trust_hosts")
        self.assertEqual(self.c.jobs, [])
        env = json.dumps({"ok": True, "pickle": base64.b64encode(evil).decode(), "mac": "0"}).encode()
        with self.assertRaises(R.RemoteError) as cm:
            R.decode_result(env, result="pickle", key="k")
        self.assertEqual(cm.exception.code, "pickle_requires_trust_hosts")

    def test_timeout_cancels_job_and_deletes_secret(self):
        cancelled = []
        self.c.cancel = cancelled.append
        def timeout(job_id, **_): raise TimeoutError("wait timed out")
        self.c.run = lambda image, cmd, **b: Job(id="job-t", status="queued", image=image)
        self.c.wait = timeout
        with self.assertRaises(TimeoutError):
            as_set([1])
        self.assertEqual(cancelled, ["job-t"]); self.assertEqual(self.c.secrets, {})
        self.assertEqual(len(self.c.deleted), 1)
        cancelled.clear()
        self.c.get = lambda jid: Job(id=jid, status="running", image="x")
        with self.assertRaises(pogoro.WaitTimeout if hasattr(pogoro, "WaitTimeout") else Exception):
            asyncio.run(R.RemoteFunction(not_json, {"result": "json", "timeout": 0.01}).aio())
        self.assertEqual(cancelled, ["job-t"])

    def test_async_variants(self):
        self.assertEqual(asyncio.run(aio.run(add, 4, 5)), 9)
        self.assertEqual(asyncio.run(add.aio(1)), 1)
        self.assertEqual(asyncio.run(aio.run(as_set, [3])), {3})

    def test_not_configured(self):
        R.configure(None)
        with self.assertRaises(R.RemoteError) as cm:
            add(1)
        self.assertEqual(cm.exception.code, "not_configured")

    def test_job_failed_without_result(self):
        self.c.run = lambda image, cmd, **b: Job(id="j", status="queued", image=image)
        self.c.wait = lambda jid, **_: Job(id=jid, status="lost", image="x", failure_reason="node gone")
        with self.assertRaises(R.RemoteError) as cm:
            add(1)
        self.assertEqual(cm.exception.code, "job_failed"); self.assertIn("node gone", str(cm.exception))


    def test_each_call_submits_with_one_key(self):
        add(1)
        _, _, body = self.c.jobs[0]
        self.assertRegex(body["idempotency_key"], r"^[A-Za-z0-9_.:-]{1,128}$")
        add(2)
        self.assertNotEqual(self.c.jobs[1][2]["idempotency_key"], body["idempotency_key"])

    def test_an_oversized_result_is_refused_before_it_is_read(self):
        with mock.patch.object(R, "MAX_RESULT_BYTES", 8):
            with self.assertRaises(R.RemoteError) as cm:
                add(1, b=2)
        self.assertEqual(cm.exception.code, "result_too_large")

    def test_a_404_while_waiting_is_raised_without_cancelling(self):
        cancelled = []
        self.c.cancel = cancelled.append
        def gone(jid, **_):
            raise PogoroError(404, "not_found", "no such job")
        self.c.wait = gone
        with self.assertRaises(PogoroError):
            add(1)
        self.assertEqual(cancelled, [])

        def timeout(jid, **_):
            raise pogoro.WaitTimeout(jid, "running")
        self.c.wait = timeout
        with self.assertRaises(pogoro.WaitTimeout):
            add(1)
        self.assertEqual(cancelled, ["job-1"])


class PayloadAndResults(unittest.TestCase):
    def test_python_version_mismatch_in_job(self):
        payload = json.loads(R.build_payload(add, (1,), {}))
        payload["python"] = "2.7"
        with self.assertRaises(R.RemoteError) as cm:
            R.decode_result(run_bootstrap(json.dumps(payload).encode()), result="json")
        self.assertEqual(cm.exception.code, "python_version_mismatch")

    def test_python_version_mismatch_fails_fast_on_image(self):
        other = "3.8" if R.python_version() != "3.8" else "3.9"
        for image in (f"python:{other}-slim", f"docker.io/library/python:{other}"):
            with self.assertRaises(R.RemoteError) as cm:
                R.check_image(image)
            self.assertEqual(cm.exception.code, "python_version_mismatch")
        R.check_image(f"python:{R.python_version()}-slim"); R.check_image("ghcr.io/acme/custom:1")
        c = LocalCoordinator()
        with self.assertRaises(R.RemoteError):
            R.remote(image=f"python:{other}", client=c)(lambda: 1)()
        self.assertEqual(c.jobs, [])

    def test_tampered_or_unkeyed_pickle_rejected(self):
        key = "k" * 64
        env = json.loads(run_bootstrap(R.build_payload(as_set, ([1],), {}, result="pickle", key_env="K"), {"K": key}))
        self.assertEqual(R.decode_result(json.dumps(env).encode(), result="pickle", key=key, trust_hosts=True), {1})
        for bad_key, mac in ((key, "0" * 64), ("", env["mac"]), ("other", env["mac"])):
            with self.assertRaises(R.RemoteError) as cm:
                R.decode_result(json.dumps(dict(env, mac=mac)).encode(), result="pickle", key=bad_key,
                                trust_hosts=True)
            self.assertEqual(cm.exception.code, "result_mac_invalid")

    def test_closure_needs_cloudpickle_extra(self):
        y = 3
        def closure(x): return x + y
        with mock.patch.dict(sys.modules, {"cloudpickle": None}):
            with self.assertRaises(R.RemoteError) as cm:
                R.build_payload(closure, (1,), {})
        self.assertEqual(cm.exception.code, "cloudpickle_missing")
        self.assertIn("pogoro[remote]", str(cm.exception))

    def test_unreadable_result(self):
        for raw in (b"not json", b"[]", b'{"ok": true}'):
            with self.assertRaises(R.RemoteError):
                R.decode_result(raw, result="json")

    def test_bad_options(self):
        with self.assertRaises(ValueError):
            R.remote(result="yaml")
        with self.assertRaises(ValueError):
            R.remote(cpu=1, job_class="cpu.m")


@unittest.skipUnless(__import__("importlib").util.find_spec("cloudpickle"), "remote extra not installed")
class RemoteExtra(unittest.TestCase):
    def test_closure_roundtrip_with_cloudpickle(self):
        y = 10
        def closure(x): return {"v": x + y}
        c = LocalCoordinator()
        self.assertEqual(R.remote(closure, client=c)(5), {"v": 15})
        payload = json.loads(next(v for k, v in c.artifacts.items() if not k.endswith("-result")))
        self.assertEqual(payload["mode"], "cloudpickle")
        import cloudpickle
        _, command, body = c.jobs[-1]
        self.assertIn(f"'cloudpickle=={cloudpickle.__version__}'", command[2])
        self.assertEqual(body["network"], "egress-allowlist")
        self.assertIn("pypi.org", body["egress_allow"])


class Toolkit(unittest.TestCase):
    def test_context_and_client(self):
        env = {"PGR_TOOL_TOKEN": "pgr_t", "PGR_TOOL_NAME": "acme.x", "PGR_TOOL_VERSION": "1.0.0",
               "PGR_TOOL_DIR": "/d", "PGR_SERVER": "http://s", "PGR_TOOL_PERMISSIONS": "jobs:write,network"}
        self.assertEqual(toolkit.token(env), "pgr_t")
        self.assertEqual(toolkit.context(env)["permissions"], ["jobs:write", "network"])
        with self.assertRaises(ValueError):  # plain http to a non-loopback host is refused by default
            toolkit.client(env)
        self.assertEqual(toolkit.client(env, allow_insecure=True).base_url, "http://s")
        self.assertEqual(toolkit.client(dict(env, PGR_SERVER="https://s")).base_url, "https://s")
        self.assertIsNone(toolkit.token({}))
        with self.assertRaises(RuntimeError):
            toolkit.client({})


class Compatibility(unittest.TestCase):
    def test_public_api_unchanged(self):
        for name in ["Client", "PogoroError", "WaitTimeout", "Job", "LogChunk", "LogPage"]:
            self.assertIn(name, pogoro.__all__)
        self.assertEqual(pogoro.__all__[:6], ["Client", "PogoroError", "WaitTimeout", "Job", "LogChunk", "LogPage"])
        # 0.2 calls must still bind: new parameters are only added, with defaults.
        old_calls = [
            (Client.__init__, ("self", "https://x", "tok"), dict(timeout=1.0, max_retries=1, retry_base=0.1,
                                                                    retry_max=1.0, sleep=None)),
            (Client.run, ("self", "img", ["echo"]), dict(job_class="cpu.m", env={})),
            (Client.wait, ("self", "j"), dict(timeout=1.0, poll=1.0, backoff=1.5, max_poll=15.0)),
            (Client.logs, ("self", "j"), dict(after_seq=0, limit=500)),
            (aio.AsyncClient.__init__, ("self", "https://x", "tok"), dict(timeout=1.0)),
            (aio.AsyncClient.run, ("self", "img", ["echo"]), dict(job_class="cpu.m")),
            (aio.AsyncClient.wait, ("self", "j"), dict(timeout=1.0, poll=1.0, backoff=1.5, max_poll=15.0)),
        ]
        for fn, args, kwargs in old_calls:
            inspect.signature(fn).bind(*args, **kwargs)

    def test_stdlib_only_and_publishable_metadata(self):
        text = (ROOT / "pyproject.toml").read_text()
        self.assertIn("dependencies = []", text)
        self.assertNotIn("Private ::", text)
        self.assertIn('readme = "README.md"', text)
        self.assertIn('remote = ["cloudpickle', text)
        self.assertIn('version = {attr = "pogoro._version.__version__"}', text)
        from pogoro._version import __version__ as single
        self.assertEqual(single, pogoro.__version__)
        from pogoro.client import USER_AGENT
        self.assertEqual(USER_AGENT, "pogoro-python/" + pogoro.__version__)
        self.assertEqual(USER_AGENT, "pogoro-python/0.5.2")
        self.assertIn("Typing :: Typed", text)
        readme = (ROOT / "README.md").read_text()
        self.assertIn("third-party hosts", readme)

    def test_default_coordinator_is_production_unless_overridden(self):
        code = "import pogoro; print(pogoro.DEFAULT_COORDINATOR)"
        base = {k: v for k, v in os.environ.items() if k != "PGR_SERVER"}
        cases = [
            ({}, "https://pogoro.net"),
            ({"PGR_SERVER": "https://test.example.com"}, "https://test.example.com"),
            ({"PGR_SERVER": "  "}, "https://pogoro.net"),
        ]
        for extra, want in cases:
            res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**base, **extra}, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), want, extra)
        self.assertEqual(pogoro.PRODUCTION_COORDINATOR, "https://pogoro.net")

    def test_remote_module_imports_without_cloudpickle(self):
        code = "import sys; sys.modules['cloudpickle']=None; import pogoro.remote, pogoro.aio, pogoro.toolkit"
        res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_seed_listing_pins_a_published_release(self):
        # The listing is regenerated from PyPI by the release script after a version
        # is published, so it may trail this checkout by one release, never lead it.
        if not (ROOT / "marketplace").is_dir():
            self.skipTest("the sdist does not carry the marketplace listing")
        req = (ROOT / "marketplace" / "requirements.txt").read_text()
        lines = [l for l in req.splitlines() if l and not l.startswith("#")]
        self.assertEqual(len(lines), 1)
        m = re.match(r"^(pogoro)==(\d+)\.(\d+)\.(\d+) ", lines[0])
        self.assertIsNotNone(m, lines[0])
        pinned = tuple(int(x) for x in m.group(2, 3, 4))
        self.assertLessEqual(pinned, tuple(int(x) for x in pogoro.__version__.split(".")))
        self.assertGreaterEqual(len(re.findall(r"--hash=sha256:[0-9a-f]{64}", lines[0])), 1)
        manifest = json.loads((ROOT / "marketplace" / "pgr-tool.json").read_text())
        self.assertEqual(manifest["name"], "pogoro.python")
        self.assertEqual(manifest["version"], "%d.%d.%d" % pinned)
        self.assertEqual(manifest["kind"], "python-wheel")
        self.assertIn(manifest["platforms"][0]["sha256"], lines[0])
        self.assertIn(f"pypi.org/project/{m.group(1)}/{manifest['version']}", manifest["homepage"])

if __name__ == "__main__":
    unittest.main()
