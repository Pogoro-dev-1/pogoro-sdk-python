"""Auto job size: the shared rule cases, the price, and how run() applies a pick."""

import io
import json
import pathlib
import threading
import unittest
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pogoro import Client, PogoroError
from pogoro import auto
from pogoro.runtimes import RUNTIMES

FIXTURES = pathlib.Path(__file__).resolve().parent / "shared"

JOB_SIZE = {"max_cpu": 16, "min_ram_mb": 128, "max_ram_mb": 65536, "ram_step_mb": 64, "max_parts": 8,
            "cpu_price_per_hour_micros": 20000, "ram_price_per_gb_hour_micros": 5000, "tick_seconds": 30,
            "currency": "USD"}
GPU = [{"name": "gpu.s", "price_per_tick_micros": 1667, "min_gpu_count": 1, "min_vram_mb": 8192}]


class SharedCases(unittest.TestCase):
    """The same cases the coordinator and the Node and Rust SDKs run."""

    def test_cases(self):
        cases = json.loads((FIXTURES / "auto_cases.json").read_text())["cases"]
        self.assertGreater(len(cases), 30)
        for c in cases:
            f = c["facts"]
            got = auto.infer(f.get("command", ""), files=f.get("files") or [], texts=f.get("texts"),
                             packages=f.get("packages") or [], installs=bool(f.get("installs")),
                             data_bytes=int(f.get("data_bytes") or 0), default_runtime=f.get("default_runtime", ""),
                             bounds=c["bounds"], gpu_classes=c["gpu_classes"])
            w = c["want"]
            self.assertEqual(
                (got.runtime, got.job_class, got.cpu, got.ram_mb, got.reasons, got.problems, got.install),
                (w["runtime"], w.get("gpu_class", ""), w.get("cpu", 0), w.get("ram_mb", 0), w["reasons"],
                 w["problems"], w.get("install") or []), c["name"])

    def test_price_matches_the_desktop(self):
        for c in json.loads((FIXTURES / "price_cases.json").read_text())["cases"]:
            e = auto.estimate(c["bounds"], cpu=c["cpu"], ram_mb=c["ram_mb"], timeout_s=c["timeout_s"])
            self.assertEqual((e.tick_micros, e.max_micros, e.hourly_micros),
                             (c["want"]["tick_micros"], c["want"]["max_micros"], c["want"]["hourly_micros"]), c["name"])

    def test_gpu_price_and_unpriced_class(self):
        e = auto.estimate({**JOB_SIZE, "gpu_classes": GPU}, job_class="gpu.s", timeout_s=120)
        self.assertEqual((e.tick_micros, e.max_micros, e.hourly_micros), (1667, 4 * 1667, 1667 * 120))
        self.assertIsNone(auto.estimate(JOB_SIZE, job_class="gpu.l"))


class Coordinator(BaseHTTPRequestHandler):
    state = {}

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/v1/job-size":
            self.state["size_reads"] = self.state.get("size_reads", 0) + 1
            return self._send(200, {**JOB_SIZE, **({"gpu_classes": GPU} if self.state.get("gpu") else {})})
        self._send(404, {"error": {"code": "not_found", "message": "no"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n))
        self.state.setdefault("posts", []).append(body)
        self._send(201, {"id": "j1", "status": "queued", "image": body["image"]})


class RunAuto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Coordinator)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.c = Client(f"http://127.0.0.1:{cls.srv.server_port}", "k", sleep=lambda s: None, max_retries=0)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Coordinator.state.clear()
        self.seen = []

    def hook(self, plan):
        self.seen.append(plan)

    def sent(self):
        return Coordinator.state["posts"][-1]

    def test_without_auto_nothing_changes(self):
        self.c.run("python -c 'import torch'")
        self.assertEqual(self.sent(), {"image": RUNTIMES["python"].image,
                                       "command": ["sh", "-c", "python -c 'import torch'"]})
        self.assertNotIn("size_reads", Coordinator.state)
        # sources= alone only tells the SDK which CUDA libraries the job uses.
        self.c.run("x", sources={"a.py": "import numpy"})
        self.assertEqual(self.sent()["command"], ["sh", "-c", "x"])
        with self.assertRaises(ValueError):
            self.c.run("x", data_bytes=10)
        with self.assertRaises(ValueError):
            self.c.run("x", resources="big")

    def test_data_science_pick_is_priced_before_submit(self):
        self.c.run("python fit.py", resources="auto", on_estimate=self.hook,
                   sources={"fit.py": "import pandas\n"}, timeout_s=600)
        plan = self.seen[0]
        self.assertEqual((plan.runtime, plan.cpu, plan.ram_mb), ("datascience", 2, 4096))
        self.assertEqual(plan.estimate.max_micros, auto.estimate(JOB_SIZE, cpu=2, ram_mb=4096, timeout_s=600).max_micros)
        body = self.sent()
        self.assertEqual((body["cpu"], body["ram_mb"], body["network"]), (2, 4096, "egress-allowlist"))
        self.assertIn("pandas", body["command"][2])
        self.assertEqual(body, plan.submit["body"])

    def test_declining_sends_nothing(self):
        with self.assertRaises(PogoroError) as cm:
            self.c.run("python -c 'import torch'", resources="auto", on_estimate=lambda p: False)
        self.assertEqual(cm.exception.code, "estimate_declined")
        self.assertNotIn("posts", Coordinator.state)

    def test_default_hook_prints_the_price(self):
        err = io.StringIO()
        with redirect_stderr(err):
            self.c.run("echo hi", resources="auto")
        self.assertIn("pogoro auto: 1 CPU, 2 GiB memory", err.getvalue())
        self.assertIn("up to $", err.getvalue())

    def test_cuda_code_gets_a_priced_gpu(self):
        Coordinator.state["gpu"] = True
        self.c.run("python -c 'import torch; torch.zeros(1).cuda()'", resources="auto", on_estimate=self.hook,
                   timeout_s=120)
        body = self.sent()
        self.assertEqual((body["image"], body["class"]), (RUNTIMES["pytorch"].image, "gpu.s"))
        self.assertNotIn("cpu", body)
        self.assertEqual(self.seen[0].estimate.max_micros, 4 * 1667)

    def test_cuda_code_without_a_gpu_price_stays_on_cpus(self):
        self.c.run("python -c 'import torch; torch.zeros(1).cuda()'", resources="auto", on_estimate=self.hook)
        self.assertEqual(self.seen[0].problems, [auto.PROBLEM_GPU_UNPRICED])
        self.assertEqual((self.sent()["cpu"], self.sent()["ram_mb"]), (4, 8192))
        self.assertNotIn("class", self.sent())

    def test_explicit_settings_win(self):
        Coordinator.state["gpu"] = True
        cuda = "python -c 'import torch; torch.zeros(1).cuda()'"
        # A size you set means CPUs; the other half is filled in.
        self.c.run(cuda, resources="auto", on_estimate=self.hook, cpu=2)
        self.assertEqual((self.sent()["cpu"], self.sent()["ram_mb"]), (2, 8192))
        self.assertNotIn("class", self.sent())
        self.assertEqual(self.seen[-1].problems, [])
        # A runtime and an image are kept.
        self.c.run("python -c 'import pandas'", resources="auto", on_estimate=self.hook, image="me/tool:1")
        self.assertEqual(self.sent()["image"], "me/tool:1")
        self.c.run("python -c 'import pandas'", resources="auto", on_estimate=self.hook, runtime="python-3.12")
        self.assertEqual(self.sent()["image"], RUNTIMES["python-3.12"].image)
        # A class is kept, and a class with no public price says so.
        self.c.run("echo", resources="auto", on_estimate=self.hook, job_class="cpu.m")
        self.assertEqual(self.sent()["class"], "cpu.m")
        self.assertNotIn("cpu", self.sent())
        self.assertIsNone(self.seen[-1].estimate)
        self.assertIn("publishes no price", self.seen[-1].describe())
        # gpu= you set is kept, and priced.
        self.c.run("python t.py", resources="auto", on_estimate=self.hook, gpu=True, timeout_s=60)
        self.assertEqual(self.sent()["class"], "gpu.s")
        self.assertEqual(self.seen[-1].estimate.max_micros, 2 * 1667)

    def test_packages_keep_a_cuda_job_on_cpus(self):
        Coordinator.state["gpu"] = True
        self.c.run("python k.py", resources="auto", on_estimate=self.hook, packages=["cupy-cuda12x"])
        self.assertEqual(self.seen[0].problems, [auto.PROBLEM_GPU_NEEDS_NETWORK])
        self.assertNotIn("class", self.sent())

    def test_plan_sends_nothing(self):
        plan = self.c.plan("python -c 'import numpy'", data_bytes=3 << 30)
        self.assertEqual((plan.cpu, plan.ram_mb), (2, 1024 + 6144))
        self.assertNotIn("posts", Coordinator.state)
        self.assertIn("2 CPUs, 7 GiB", plan.describe())

    def test_invoke_passes_auto_through(self):
        self.c.plan("echo", job_size=JOB_SIZE)  # no read when the answer is given
        self.assertNotIn("size_reads", Coordinator.state)


def _uses_numpy(v):
    import numpy as np
    return float(np.sum(v))


class RemoteAuto(unittest.TestCase):
    def test_remote_function_source_drives_the_pick(self):
        from pogoro.remote import _Call
        seen = []

        class Fake:
            def job_size(self):
                return dict(JOB_SIZE)

        c = _Call(Fake(), "p", _uses_numpy, ([1],), {},
                  {"result": "json", "serializer": "source", "resources": "auto", "on_estimate": seen.append})
        self.assertEqual((c.job_options["cpu"], c.job_options["ram_mb"]), (2, 4096))
        self.assertIn("'numpy'", c.command[2])
        self.assertTrue(c.image.startswith("python:"))
        self.assertEqual(seen[0].runtime, "datascience")
        self.assertIsNotNone(seen[0].estimate)


if __name__ == "__main__":
    unittest.main()
