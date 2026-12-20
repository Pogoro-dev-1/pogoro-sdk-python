"""Runtimes, packages, GPU, sign-in lookup, invoke and cost limits."""

import asyncio
import json
import os
import pathlib
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import pogoro
from pogoro import BudgetExceeded, Client, JobFailed, PogoroError, Result, WaitTimeout
from pogoro.aio import AsyncClient
from pogoro.client import check_server_url, resolve_login
from pogoro.models import Job, format_usd
from pogoro.runtimes import RUNTIMES, build_job, runtime_ids, shell_quote

ROOT = pathlib.Path(__file__).resolve().parents[1]


class BuildJob(unittest.TestCase):
    def test_table_is_pinned_and_has_no_alpine_default(self):
        self.assertEqual(runtime_ids(), ["python", "python-3.12", "python-3.13", "datascience", "node", "ubuntu",
                                         "cuda", "pytorch", "pytorch-cpu"])
        for rt in RUNTIMES.values():
            tag = rt.image.rsplit(":", 1)[1]
            self.assertNotIn(tag, ("latest", "3"), rt.id)
            self.assertNotIn("alpine", rt.image)
        self.assertTrue(RUNTIMES["cuda"].gpu and RUNTIMES["pytorch"].gpu)
        self.assertFalse(RUNTIMES["pytorch-cpu"].gpu)
        self.assertEqual(RUNTIMES["pytorch-cpu"].image, RUNTIMES["pytorch"].image)

    def test_string_runs_under_sh(self):
        image, argv, opts = build_job("echo hi")
        self.assertEqual((image, argv, opts), ("python:3.13-slim", ["sh", "-c", "echo hi"], {}))

    def test_list_runs_as_is(self):
        self.assertEqual(build_job(["node", "x.js"], runtime="node")[1], ["node", "x.js"])

    def test_bad_inputs(self):
        for kwargs in ({"runtime": "nope"}, {"runtime": "python", "image": "x"}, {"gpu": "xl"},
                       {"image": ""}, {"packages": ["--index-url=http://evil"]}, {"packages": ["a b"]},
                       {"packages": [""]}, {"packages": ["x"], "image": "debian:12"},
                       {"packages": ["x"], "runtime": "ubuntu"}):
            with self.assertRaises(ValueError, msg=kwargs):
                build_job("true", **kwargs)
        with self.assertRaises(TypeError):
            build_job(["a", 1])

    def test_gpu_picks_runtime_and_class(self):
        image, _, opts = build_job("python t.py", gpu=True)
        self.assertEqual((image, opts["class"]), (RUNTIMES["pytorch"].image, "gpu.s"))
        image, _, opts = build_job("nvidia-smi", gpu="m", default_runtime="ubuntu")
        self.assertEqual((image, opts["class"]), (RUNTIMES["cuda"].image, "gpu.m"))
        self.assertEqual(build_job("x", gpu="gpu.l", image="me/img:1")[2]["class"], "gpu.l")

    def test_gpu_runtime_implies_class_unless_sized(self):
        self.assertEqual(build_job("x", runtime="cuda")[2], {"class": "gpu.s"})
        self.assertEqual(build_job("x", runtime="cuda", options={"cpu": 2})[2], {"cpu": 2})
        self.assertEqual(build_job("x", runtime="cuda", options={"class": "cpu.m"})[2], {"class": "cpu.m"})

    def test_gpu_conflicts(self):
        with self.assertRaises(ValueError):
            build_job("x", gpu=True, options={"class": "cpu.m"})
        with self.assertRaises(ValueError):
            build_job("x", gpu=True, options={"cpu": 4})
        with self.assertRaises(ValueError):
            build_job("x", gpu=True, options={"network": "egress-allowlist"})
        with self.assertRaises(ValueError) as cm:
            build_job("x", gpu=True, packages=["numpy"])
        self.assertIn("no network", str(cm.exception))

    def test_packages_install_then_run_with_registry_only_network(self):
        image, argv, opts = build_job(["python", "-c", "print('it''s')"], packages=["numpy>=2", "scipy"])
        self.assertEqual(image, "python:3.13-slim")
        self.assertEqual(opts["network"], "egress-allowlist")
        self.assertEqual(opts["egress_allow"], ["pypi.org", "files.pythonhosted.org"])
        self.assertEqual(argv[:2], ["sh", "-c"])
        self.assertIn("pip install", argv[2])
        self.assertIn("-- 'numpy>=2' 'scipy'", argv[2])
        # The shell really runs the quoted argv unchanged.
        tail = argv[2].split(" && ", 1)[1].replace("exec ", "printf '%s\\n' ", 1)
        out = subprocess.run(["sh", "-c", tail], capture_output=True, text=True).stdout
        self.assertEqual(out.splitlines(), ["python", "-c", "print('it''s')"])

    def test_packages_keep_user_hosts_and_refuse_closed_network(self):
        _, _, opts = build_job("x", packages=["a"], options={"egress_allow": ["api.example.com"]})
        self.assertEqual(opts["egress_allow"], ["api.example.com", "pypi.org", "files.pythonhosted.org"])
        with self.assertRaises(ValueError):
            build_job("x", packages=["a"], options={"network": "none"})

    def test_datascience_installs_its_stack(self):
        _, argv, opts = build_job("python fit.py", runtime="datascience", packages=["numpy", "xgboost"])
        self.assertIn("'numpy' 'pandas' 'scipy' 'scikit-learn' 'matplotlib' 'xgboost'", argv[2])
        self.assertTrue(argv[2].endswith(" && python fit.py"))
        self.assertEqual(opts["network"], "egress-allowlist")

    def test_node_packages_use_npm(self):
        _, argv, opts = build_job("node x.js", runtime="node", packages=["lodash@4"])
        self.assertIn("npm install --prefix /", argv[2])
        self.assertEqual(opts["egress_allow"], ["registry.npmjs.org"])

    def test_custom_image_with_installer(self):
        image, argv, opts = build_job("python x.py", image="me/py:1", packages=["numpy"], installer="pip")
        self.assertEqual(image, "me/py:1")
        self.assertIn("pip install", argv[2])
        with self.assertRaises(ValueError):
            build_job("x", runtime="python", installer="pip")

    def test_shell_quote(self):
        for s in ["", "a b", "it's", "$(rm -rf /)", "`x`", "\\n"]:
            out = subprocess.run(["sh", "-c", "printf %s " + shell_quote(s)], capture_output=True, text=True).stdout
            self.assertEqual(out, s)


class Login(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("PGR_")}
        p = mock.patch.dict(os.environ, {**clean, "HOME": self.home.name}, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def save(self, obj):
        d = pathlib.Path(self.home.name) / ".pogoro"
        d.mkdir()
        (d / "config.json").write_text(json.dumps(obj))

    def test_no_key_says_what_to_do(self):
        with self.assertRaises(PogoroError) as cm:
            resolve_login()
        self.assertEqual(cm.exception.code, "not_signed_in")
        self.assertIn("PGR_API_KEY", cm.exception.message)

    def test_env_order(self):
        with mock.patch.dict(os.environ, SPW_API_KEY="old", SPW_SERVER="https://old.example"):
            with self.assertRaises(PogoroError):  # the old prefix is not read
                resolve_login()
        os.environ.update(PGR_TOKEN="tok", PGR_SERVER="https://a.example")
        self.assertEqual(resolve_login(), ("https://a.example", "tok"))
        os.environ["PGR_API_KEY"] = "new"
        self.assertEqual(resolve_login(), ("https://a.example", "new"))
        self.assertEqual(resolve_login("https://b.example", "t"), ("https://b.example", "t"))

    def test_saved_login_used_for_its_own_server_only(self):
        self.save({"server": "https://pogoro.net/", "token": "saved"})
        self.assertEqual(resolve_login(), ("https://pogoro.net/", "saved"))
        self.assertEqual(resolve_login("https://POGORO.net:443"), ("https://POGORO.net:443", "saved"))
        with self.assertRaises(PogoroError):
            resolve_login("https://evil.example")
        os.environ["PGR_SERVER"] = "https://test.example.com"
        with self.assertRaises(PogoroError):
            resolve_login()

    def test_encrypted_config_is_not_read(self):
        self.save({"version": 2, "server": "https://pogoro.net", "token": "x"})
        with self.assertRaises(PogoroError):
            resolve_login()

    def test_server_url_checks(self):
        self.assertEqual(check_server_url("https://pogoro.net/"), "https://pogoro.net")
        self.assertEqual(check_server_url("http://127.0.0.1:8080"), "http://127.0.0.1:8080")
        self.assertEqual(check_server_url("http://[::1]:1"), "http://[::1]:1")
        for bad in ("pogoro.net", "ftp://x", "http://example.com", "https://u:p@x", "https://x/?a=1"):
            with self.assertRaises(ValueError, msg=bad):
                check_server_url(bad)
        self.assertEqual(check_server_url("http://devhost.lan", allow_insecure=True), "http://devhost.lan")


class Costs(unittest.TestCase):
    def test_cost_fields(self):
        base = {"id": "j", "image": "i", "class": "c"}
        self.assertEqual(Job.from_api({**base, "status": "running", "running_cost_micros": 1500}).cost_micros, 1500)
        # A finished job is reported before its usage, so estimated_cost_micros can
        # still be the maximum cost; a job cancelled in the queue keeps it forever.
        done = Job.from_api({**base, "status": "succeeded", "running_cost_micros": 1600,
                             "estimated_cost_micros": 90_000})
        self.assertEqual(done.cost_micros, 1600)
        never_ran = Job.from_api({**base, "status": "cancelled", "estimated_cost_micros": 90_000})
        self.assertEqual(never_ran.cost_micros, 0)
        self.assertAlmostEqual(done.cost_usd, 0.0016)
        self.assertEqual(format_usd(1560), "$0.0016")
        self.assertEqual(format_usd(12_345_678), "$12.35")

    def test_result_raise_for_status(self):
        ok = Result(Job.from_api({"id": "j", "image": "i", "class": "c", "status": "succeeded", "exit_code": 0}))
        self.assertIs(ok.raise_for_status(), ok)
        bad = Result(Job.from_api({"id": "j", "image": "i", "class": "c", "status": "failed", "exit_code": 3}), "boom")
        with self.assertRaises(JobFailed) as cm:
            bad.raise_for_status()
        self.assertEqual(cm.exception.result.output, "boom")
        self.assertIn("exit code 3", str(cm.exception))


class Server(BaseHTTPRequestHandler):
    """A job that runs forever and gets more expensive at each read."""
    state = {}

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else None
        self.state.setdefault("posts", []).append((self.path, body))
        if self.path == "/v1/jobs":
            return self._send(201, {"id": "j9", "status": "queued", "image": body["image"], "class": "cpu.m"})
        if self.path == "/v1/jobs/j9/cancel":
            if self.state.get("cancel_409"):
                return self._send(409, {"error": {"code": "conflict", "message": "already finished"}})
            return self._send(200, {})
        self._send(404, {"error": {"code": "not_found", "message": "no"}})

    def do_GET(self):
        if self.path == "/v1/jobs/j9":
            self.state["reads"] = self.state.get("reads", 0) + 1
            return self._send(200, {"id": "j9", "status": "running", "image": "i", "class": "cpu.m",
                                    "running_cost_micros": 400_000 * self.state["reads"]})
        if self.path.startswith("/v1/jobs/j9/logs"):
            if self.state.get("logs_fail"):
                return self._send(500, {"error": {"code": "internal", "message": "x"}})
            after = int(self.path.split("after_seq=")[1].split("&")[0])
            seq = self.state["reads"]
            chunks = [{"seq": seq, "text": f"line{seq}\n"}] if seq > after else []
            return self._send(200, {"chunks": chunks, "next_seq": max(seq, after)})
        if self.path == "/v1/whoami":
            return self._send(200, {"kind": "key", "account": "a", "org": "o", "org_id": "1", "scopes": []})
        if self.path.startswith("/v1/jobs?"):
            return self._send(200, {"jobs": [
                {"id": "a", "status": "succeeded", "image": "i", "class": "c", "estimated_cost_micros": 90_000,
                 "running_cost_micros": 10},
                {"id": "b", "status": "running", "image": "i", "class": "c", "running_cost_micros": 5}]})
        self._send(404, {"error": {"code": "not_found", "message": "no"}})


class Invoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Server.state.clear()
        self.c = Client(self.url, "k", sleep=lambda s: None, max_retries=0)

    def cancels(self):
        return [p for p, _ in Server.state["posts"] if p.endswith("/cancel")]

    def test_budget_cancels_job(self):
        seen = []
        with self.assertRaises(BudgetExceeded) as cm:
            self.c.invoke("sleep 999", max_cost_usd=1.0, on_log=seen.append)
        self.assertEqual(cm.exception.job.cost_micros, 1_200_000)
        self.assertEqual(self.cancels(), ["/v1/jobs/j9/cancel"])
        self.assertEqual(seen, ["line1\n", "line2\n", "line3\n"])

    def test_timeout_cancels_job_and_tolerates_finished_job(self):
        Server.state["cancel_409"] = True
        with self.assertRaises(WaitTimeout):
            self.c.invoke("sleep 999", timeout=0)
        self.assertEqual(len(self.cancels()), 1)

    def test_log_failures_do_not_cancel(self):
        Server.state["logs_fail"] = True
        with self.assertRaises(BudgetExceeded):
            self.c.invoke("x", max_cost_usd=0.5)
        self.assertEqual(len(self.cancels()), 1)  # only the budget cancel

    def test_async_budget(self):
        ac = AsyncClient(self.url, "k", sleep=lambda s: None, max_retries=0)

        async def go():
            with self.assertRaises(BudgetExceeded):
                await ac.invoke("x", max_cost_usd=0.5)
        asyncio.run(go())
        self.assertEqual(len(self.cancels()), 1)

    def test_whoami_and_spend(self):
        self.assertEqual(self.c.whoami()["kind"], "key")
        spend = self.c.spend(limit=2)
        self.assertEqual(spend["total_micros"], 15)
        self.assertEqual([j["cost_micros"] for j in spend["jobs"]], [10, 5])

    def test_module_helpers_use_default_client(self):
        pogoro.set_default_client(self.c)
        self.addCleanup(pogoro.set_default_client, None)
        self.assertEqual(pogoro.run("echo hi").id, "j9")
        self.assertEqual(Server.state["posts"][-1][1]["command"], ["sh", "-c", "echo hi"])


if __name__ == "__main__":
    unittest.main()


def _top(x):
    return x + 1


class RemoteCallPlan(unittest.TestCase):
    def plan(self, **opts):
        from pogoro.remote import _Call
        return _Call(object(), "p", _top, (1,), {}, {"result": "json", "serializer": "source", **opts})

    def test_default_image_matches_interpreter(self):
        import sys
        c = self.plan()
        self.assertEqual(c.image, "python:%d.%d-slim" % sys.version_info[:2])
        self.assertEqual(c.command[:2], ["python", "-c"])
        self.assertNotIn("network", c.job_options)

    def test_packages_are_installed_first(self):
        c = self.plan(packages=["numpy"], job_class="cpu.m")
        self.assertEqual(c.command[:2], ["sh", "-c"])
        self.assertIn("'numpy'", c.command[2])
        self.assertEqual(c.job_options["class"], "cpu.m")
        self.assertEqual(c.job_options["network"], "egress-allowlist")

    def test_gpu_uses_pytorch_runtime(self):
        c = self.plan(gpu=True)
        self.assertEqual((c.image, c.job_options["class"]), (RUNTIMES["pytorch"].image, "gpu.s"))
