"""The CUDA fallback (pogoro.accel), gpu_enabled / emulate_gpu, run_many and key limits."""

import base64
import gzip
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pogoro import BudgetExceeded, Client, KeyLimitExceeded, PogoroError, accel
from pogoro.runtimes import ACCEL_DIR, RUNTIMES, accel_shim, build_job

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = pathlib.Path(__file__).resolve().parent / "shared"
HAS_TORCH = importlib.util.find_spec("torch") is not None

JOB_SIZE = {"max_cpu": 16, "min_ram_mb": 128, "max_ram_mb": 65536, "ram_step_mb": 64,
            "cpu_price_per_hour_micros": 20000, "ram_price_per_gb_hour_micros": 5000, "tick_seconds": 30,
            "currency": "USD"}
GPU = [{"name": "gpu.s", "price_per_tick_micros": 1667, "min_gpu_count": 1, "min_vram_mb": 8192}]


class Shim(unittest.TestCase):
    def test_shim_is_this_file_and_pinned_for_the_other_sdks(self):
        src = (ROOT / "pogoro" / "accel.py").read_bytes()
        self.assertEqual(gzip.decompress(base64.b64decode(accel_shim())), src)
        self.assertEqual(accel_shim(), accel_shim())  # same bytes every time
        pin = json.loads((SHARED / "accel_shim.json").read_text())
        self.assertEqual(pin["sha256"], hashlib.sha256(src).hexdigest(),
                         "accel.py changed: run scripts/accel-shim.py and copy tests/shared/accel_shim.json "
                         "and the .b64 file to the Node and Rust SDKs")
        self.assertEqual(pin["version"], accel.SHIM_VERSION)
        self.assertEqual((SHARED / "accel_shim.b64").read_text().strip(), accel_shim())

    def test_shim_uses_only_the_standard_library(self):
        import re
        src = (ROOT / "pogoro" / "accel.py").read_text()
        self.assertIsNone(re.search(r"^(from \.|from pogoro|import pogoro)", src, re.M))

    def test_cpu_count_is_positive(self):
        self.assertGreaterEqual(accel.cpu_count(), 1)
        self.assertLessEqual(accel.cpu_count(), os.cpu_count() or 1)

    def test_bad_settings(self):
        with self.assertRaises(ValueError):
            accel.enable("tpu")
        self.assertFalse(accel.status()["enabled"])


class Job(unittest.TestCase):
    def test_cpu_fallback_job(self):
        image, argv, opts = build_job("python train.py", emulate_gpu=True, options={"cpu": 4, "ram_mb": 8192})
        self.assertEqual(image, RUNTIMES["pytorch-cpu"].image)
        self.assertEqual(argv[:2], ["sh", "-c"])
        self.assertTrue(argv[2].endswith("unset PGR_ACCEL_SHIM; python train.py"), argv[2])
        self.assertEqual(opts["env"]["PGR_ACCEL"], "auto")
        self.assertEqual(opts["env"]["PGR_ACCEL_SHIM"], accel_shim())
        self.assertNotIn("class", opts)
        self.assertNotIn("network", opts)  # no install: the job keeps no network

    def test_fallback_keeps_user_env_list_commands_and_packages(self):
        _, argv, opts = build_job(["python", "it's.py"], emulate_gpu=True, packages=["opencv-python-headless"],
                                  options={"env": {"A": "1"}})
        self.assertEqual(opts["env"]["A"], "1")
        self.assertEqual(opts["network"], "egress-allowlist")
        line = argv[2]
        self.assertLess(line.index("PGR_ACCEL_SHIM"), line.index("pip install"))
        self.assertTrue(line.endswith("&& exec 'python' 'it'\"'\"'s.py'"), line)

    def test_fallback_maps_gpu_runtimes_and_refuses_gpu(self):
        self.assertEqual(build_job("x", emulate_gpu=True, runtime="pytorch")[0], RUNTIMES["pytorch-cpu"].image)
        self.assertEqual(build_job("x", emulate_gpu=True, image="me/img:1")[0], "me/img:1")
        for kw in ({"gpu": True}, {"runtime": "cuda"}, {"options": {"class": "gpu.m"}}):
            with self.assertRaises(ValueError, msg=kw):
                build_job("x", emulate_gpu=True, **kw)

    def test_prefix_installs_the_shim_in_a_real_shell(self):
        # The job's shell writes the shim and puts it first on PYTHONPATH; any
        # Python the command starts then loads it.
        _, argv, opts = build_job([sys.executable, "-c",
                                   "import sys, os; m = sys.modules.get('sitecustomize'); "
                                   "print(getattr(m, 'SHIM_VERSION', None), 'PGR_ACCEL_SHIM' in os.environ)"],
                                  image="local", emulate_gpu=True)
        env = dict(os.environ, **opts["env"])
        with tempfile.TemporaryDirectory() as tmp:
            line = argv[2].replace(ACCEL_DIR, tmp + "/pgr-accel")
            out = subprocess.run(["sh", "-c", line], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), f"{accel.SHIM_VERSION} False")

    def test_sitecustomize_chains_to_the_image_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            mine, theirs = pathlib.Path(tmp, "a"), pathlib.Path(tmp, "b")
            mine.mkdir(), theirs.mkdir()
            (mine / "sitecustomize.py").write_bytes((ROOT / "pogoro" / "accel.py").read_bytes())
            (theirs / "sitecustomize.py").write_text("import builtins; builtins.PGR_IMAGE_SITE = 1\n")
            env = dict(os.environ, PYTHONPATH=f"{mine}:{theirs}", PGR_ACCEL="cpu")
            out = subprocess.run([sys.executable, "-c", "import builtins, sitecustomize as s; "
                                  "print(builtins.PGR_IMAGE_SITE, s.chained.__file__.endswith('b/sitecustomize.py'))"],
                                 env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "1 True", out.stderr)


TORCH_SCRIPT = r'''
import pogoro.accel as a
a.enable(threads=2)
import torch, torch.nn as nn
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU(), nn.Flatten(), nn.LazyLinear(2)).cuda()
x = torch.randn(2, 3, 8, 8, device="cuda")
assert x.to(dev).device.type == x.cuda().device.type == x.new_zeros(1, device="cuda:0").device.type == "cpu"
opt = torch.optim.Adam(m.parameters())
scaler = torch.cuda.amp.GradScaler()
with torch.autocast("cuda", dtype=torch.float16):
    loss = m(x).float().sum()
scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
torch.cuda.manual_seed_all(0); torch.manual_seed(0)
e1, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
e1.record(); e2.record(); torch.cuda.synchronize(); assert e1.elapsed_time(e2) >= 0
p = __import__("tempfile").mktemp(); torch.save(m.state_dict(), p); torch.load(p)
assert torch.get_num_threads() == 2
assert torch.compile(lambda t: (t * 2).sin())(torch.ones(2, device="cuda")).device.type == "cpu"
a.disable()
assert not torch.cuda.is_available()
print("ok", a.bf16_supported())
'''

@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class Torch(unittest.TestCase):
    """Run in a child process so the patches never touch this one."""

    def run_py(self, code):
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-4000:])
        return out.stdout.strip().splitlines()[-1]

    def test_cuda_code_runs_on_the_cpu(self):
        self.assertTrue(self.run_py(TORCH_SCRIPT).startswith("ok"))



class Coordinator(BaseHTTPRequestHandler):
    state = {}
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_PATCH(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        self.state.setdefault("patches", []).append((self.path, body))
        self._send(200, {"id": "k1", **body})

    def do_DELETE(self):
        self.state.setdefault("deletes", []).append(self.path)
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        st = self.state
        if self.path == "/v1/whoami":
            return self._send(200, {"kind": "api_key", "key": {"id": "k1", "daily_job_limit": 50,
                                                               "usage": {"jobs_today": 3}}})
        if self.path == "/v1/keys":
            return self._send(200, {"keys": [{"id": "k1", "name": "ci"}]})
        if self.path == "/v1/job-size":
            return self._send(200, {**JOB_SIZE, **({"gpu_classes": GPU} if st.get("gpu") else {})})
        if self.path.startswith("/v1/jobs/") and "/logs" in self.path:
            jid = self.path.split("/")[3]
            after = int(self.path.split("after_seq=")[1].split("&")[0])
            chunks = [{"seq": 1, "text": f"out {jid}\n"}] if after < 1 else []
            return self._send(200, {"chunks": chunks, "next_seq": 1, "status": "running"})
        if self.path.startswith("/v1/jobs/"):
            jid = self.path.split("/")[3]
            with self.lock:
                if jid in st.setdefault("cancelled", set()):
                    return self._send(200, {"id": jid, "status": "cancelled", "image": "i"})
                n = st.setdefault("polls", {}).get(jid, 0) + 1
                st["polls"][jid] = n
            done = n >= 2
            return self._send(200, {"id": jid, "status": "succeeded" if done else "running", "image": "i",
                                    "exit_code": 0 if done else None, "running_cost_micros": st.get("cost", 1000)})
        self._send(404, {"error": {"code": "not_found", "message": "no"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else {}
        st = self.state
        if self.path.endswith("/cancel"):
            with self.lock:
                st.setdefault("cancelled", set()).add(self.path.split("/")[3])
            return self._send(202, {})
        with self.lock:
            st.setdefault("posts", []).append(body)
            refuse = st.get("refuse")
            got = refuse(body) if refuse else None
            if got:
                return self._send(got[0], {"error": got[1]})
            jid = f"j{len(st['posts'])}"
        self._send(201, {"id": jid, "status": "queued", "image": body.get("image", "")})


class Client_(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Coordinator)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.c = Client(f"http://127.0.0.1:{cls.srv.server_port}", "k", sleep=lambda s: None, max_retries=2)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Coordinator.state.clear()

    def posts(self):
        return Coordinator.state.get("posts", [])

    def test_auto_without_gpu_prices_runs_the_fallback(self):
        job = self.c.run("python pose.py", gpu_enabled=True)
        (body,) = self.posts()
        self.assertEqual((body["cpu"], body["ram_mb"], body["image"]), (4, 8192, RUNTIMES["pytorch-cpu"].image))
        self.assertIn("PGR_ACCEL_SHIM", body["env"])
        self.assertIn("no GPU price", job.fallback)

    def test_auto_with_packages_runs_the_fallback(self):
        Coordinator.state["gpu"] = True
        job = self.c.run("python pose.py", gpu_enabled=True, packages=["opencv-python-headless"], cpu=8, ram_mb=16384)
        (body,) = self.posts()
        self.assertEqual((body["cpu"], body["ram_mb"]), (8, 16384))
        self.assertTrue(job.fallback)

    def test_auto_takes_the_gpu_and_falls_back_when_refused(self):
        Coordinator.state["gpu"] = True
        job = self.c.run("python train.py", gpu_enabled=True)
        self.assertEqual(self.posts()[0]["class"], "gpu.s")
        self.assertEqual(job.fallback, "")
        Coordinator.state["posts"] = []
        Coordinator.state["refuse"] = lambda b: (403, {"code": "identity_required", "message": "GPU classes requires a verified account."}) if b.get("class") else None
        job = self.c.run("python train.py", gpu_enabled=True)
        first, second = self.posts()
        self.assertEqual(first["class"], "gpu.s")
        self.assertNotIn("class", second)
        self.assertEqual(second["env"]["PGR_ACCEL"], "auto")
        self.assertIn("refused", job.fallback)

    def test_gpu_enabled_switch(self):
        self.assertFalse(self.c.gpu_enabled)
        self.c.run("python a.py")
        self.assertNotIn("env", self.posts()[-1])  # off: a plain job
        on = Client(self.c.base_url, "k", sleep=lambda s: None, gpu_enabled=True)
        on.run("python a.py")
        self.assertIn("PGR_ACCEL_SHIM", self.posts()[-1]["env"])
        on.run("python a.py", gpu_enabled=False)
        self.assertNotIn("env", self.posts()[-1])
        old = os.environ.get("PGR_GPU_ENABLED")
        os.environ["PGR_GPU_ENABLED"] = "1"
        try:
            self.assertTrue(Client(self.c.base_url, "k").gpu_enabled)
        finally:
            if old is None:
                del os.environ["PGR_GPU_ENABLED"]
            else:
                os.environ["PGR_GPU_ENABLED"] = old
        with self.assertRaises(ValueError):
            self.c.run("x", emulate_gpu=True, gpu=True)

    def test_other_refusals_are_raised(self):
        Coordinator.state["gpu"] = True
        Coordinator.state["refuse"] = lambda b: (400, {"code": "invalid", "message": "timeout_s is too big"})
        with self.assertRaises(PogoroError):
            self.c.run("x", gpu_enabled=True)
        self.assertEqual(len(self.posts()), 1)

    def test_auto_with_resources_auto_falls_back_for_cuda_code(self):
        job = self.c.run("python t.py", resources="auto", gpu_enabled=True, on_estimate=lambda p: True,
                         sources={"t.py": "import torch\nx = torch.zeros(1).cuda()\n"})
        (body,) = self.posts()
        self.assertEqual(body["image"], RUNTIMES["pytorch-cpu"].image)
        self.assertEqual((body["cpu"], body["ram_mb"]), (4, 8192))
        self.assertIn("PGR_ACCEL_SHIM", body["env"])
        plan = self.c.plan("python t.py", emulate_gpu=True, job_size=JOB_SIZE,
                           sources={"t.py": "import torch\nx = torch.zeros(1).cuda()\n"})
        self.assertIn("cuda_fallback", plan.reasons)
        self.assertNotIn("gpu_unpriced", plan.problems)
        self.assertIn("CUDA fallback", plan.describe())

    def test_key_limit_is_typed_and_not_retried(self):
        Coordinator.state["refuse"] = lambda b: (429, {"code": "key_limit_reached", "limit": "monthly_spend",
                                                       "message": "this key reached its monthly spend limit"})
        with self.assertRaises(KeyLimitExceeded) as cm:
            self.c.run("x")
        self.assertEqual(cm.exception.limit, "monthly_spend")
        self.assertEqual(len(self.posts()), 1)

    def test_keys(self):
        self.assertEqual(self.c.key_usage()["usage"]["jobs_today"], 3)
        self.assertEqual(self.c.list_keys()[0]["name"], "ci")
        self.c.create_key("ci", monthly_spend_limit_usd=12.5, concurrent_job_limit=2)
        self.assertEqual(self.posts()[-1], {"name": "ci", "scopes": ["jobs:read", "jobs:write", "artifacts", "secrets"],
                                            "monthly_spend_limit_micros": 12_500_000,
                                            "concurrent_job_limit": 2})
        self.c.update_key("k1", daily_job_limit=0, expires_at="")
        self.assertEqual(Coordinator.state["patches"], [("/v1/keys/k1", {"daily_job_limit": 0, "expires_at": ""})])
        self.c.delete_key("k1")
        self.assertEqual(Coordinator.state["deletes"], ["/v1/keys/k1"])

    def test_run_many_runs_all_in_order(self):
        seen = []
        rs = self.c.run_many(["a", {"command": "b", "env": {"X": "1"}}, "c"], parallel=2,
                        on_done=lambda i, r: seen.append(i))
        self.assertEqual([r.job.status for r in rs], ["succeeded"] * 3)
        self.assertEqual(sorted(seen), [0, 1, 2])
        self.assertEqual(sorted(p["command"][2] for p in self.posts()), ["a", "b", "c"])
        self.assertEqual([p.get("env") for p in self.posts() if p["command"][2] == "b"], [{"X": "1"}])
        self.assertTrue(all(r.output.startswith("out j") for r in rs))

    def test_run_many_waits_out_the_key_concurrency_limit(self):
        hits = {"n": 0}

        def refuse(b):
            if b["command"][2] == "b" and hits["n"] < 2:
                hits["n"] += 1
                return 429, {"code": "key_limit_reached", "limit": "concurrent_jobs", "message": "2 at once"}
            return None
        Coordinator.state["refuse"] = refuse
        rs = self.c.run_many(["a", "b"], parallel=2)
        self.assertEqual(len(rs), 2)
        self.assertEqual(hits["n"], 2)

    def test_run_many_budget_stops_the_rest(self):
        Coordinator.state["cost"] = 600_000
        with self.assertRaises(BudgetExceeded):
            self.c.run_many(["a", "b", "c", "d"], parallel=1, max_cost_usd=1.0)
        self.assertLessEqual(len(self.posts()), 3)

    def test_run_many_errors(self):
        Coordinator.state["refuse"] = lambda b: (400, {"code": "invalid", "message": "bad"}) if b["command"][2] == "b" else None
        rs = self.c.run_many(["a", "b"], keep_going=True)
        self.assertEqual(rs[0].job.status, "succeeded")
        self.assertIsInstance(rs[1], PogoroError)
        with self.assertRaises(PogoroError):
            self.c.run_many(["a", "b"])


if __name__ == "__main__":
    unittest.main()
