import json
import os
import subprocess
import tempfile
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parents[1]
EXAMPLES = ROOT / "examples"
ID = "11111111-1111-1111-1111-111111111111"
ART = "22222222-2222-2222-2222-222222222222"
RESULT = "33333333-3333-3333-3333-333333333333"
PROJECT = "44444444-4444-4444-4444-444444444444"
# Each example prints what it would print against a real coordinator.
EXPECTED = {"inline_remote.py": "hello\n", "gpu_anywhere.py": "['hello', 'hello']\n",
            "video_batch.py": "2 jobs, 27000 frames, at most $0.0450 on CPUs\n"
                              "demo.mp4 [0, 18000): succeeded\ndemo.mp4 [18000, 27000): succeeded\n"}

class Fake(BaseHTTPRequestHandler):
    seen = []
    def log_message(self, *_): pass
    def _send(self, obj, code=200):
        raw = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
    outputs = []
    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""
    def do_PUT(self):
        # A presigned upload: it carries no API token by design.
        self._body(); self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers()
    def do_POST(self):
        Fake.seen.append((self.path, self.headers.get("Authorization")))
        raw = self._body()
        path = self.path.split("?", 1)[0]
        if path == "/v1/artifacts":
            port = self.server.server_port
            return self._send({"id": ART, "put_url": f"http://127.0.0.1:{port}/blob/in", "headers": {}}, 201)
        if path.startswith("/v1/artifacts/") and path.endswith("/complete"):
            return self._send({"id": ART, "name": "in", "version": "v1"})
        if path == "/v1/jobs" and raw:
            Fake.outputs.extend(o["artifact"] for o in json.loads(raw).get("outputs") or [])
        self._send({"id": ID, "status": "queued", "image": "alpine:3", "class": "cpu.m"}, 201)
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/blob/result":
            raw = json.dumps({"ok": True, "value": "hello"}).encode(); self.send_response(200)
            self.send_header("Content-Length", str(len(raw))); self.end_headers(); return self.wfile.write(raw)
        Fake.seen.append((self.path, self.headers.get("Authorization")))
        if path == "/v1/job-size":
            return self._send({"max_cpu": 16, "max_ram_mb": 65536, "ram_step_mb": 64, "tick_seconds": 30,
                               "cpu_price_per_hour_micros": 20000, "ram_price_per_gb_hour_micros": 5000})
        if path == "/v1/projects":
            return self._send({"projects": [{"id": PROJECT, "name": "default"}]})
        if path == f"/v1/jobs/{ID}":
            return self._send({"id": ID, "status": "succeeded", "image": "python", "class": "cpu.m"})
        if path == "/v1/artifacts":
            return self._send({"artifacts": [{"id": RESULT, "project_id": PROJECT, "name": n, "version": "v1"} for n in Fake.outputs]})
        if path == f"/v1/artifacts/{RESULT}/get":
            return self._send({"url": f"http://127.0.0.1:{self.server.server_port}/blob/result"})
        if self.path.split("?", 1)[0].startswith("/v1/jobs/") and self.path.split("?", 1)[0].endswith("/logs"):
            if "after_seq=1" in self.path:
                return self._send({"chunks": [], "next_seq": 1, "status": "succeeded"})
            return self._send({"chunks": [{"seq": 1, "text": "hello\n"}], "next_seq": 1, "status": "succeeded"})
        self._send({"error": {"code": "not_found", "message": "missing"}}, 404)

class DocumentationExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
    def test_every_script_runs_against_local_fake(self):
        scripts = sorted(EXAMPLES.glob("*.py")); self.assertTrue(scripts)
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        home = tmp.name  # no saved CLI sign-in is read
        for script in scripts:
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT), "PGR_API_KEY": "pgr_docs_test_only_key",
                   "HOME": home}
            result = subprocess.run([sys.executable, str(script), f"http://127.0.0.1:{self.server.server_port}"], cwd=ROOT,
                                    env=env, text=True, capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, EXPECTED.get(script.name, ID + "\nhello\n"))
        self.assertTrue(Fake.seen)
        self.assertTrue(all(auth == "Bearer pgr_docs_test_only_key" for _, auth in Fake.seen))
    def test_source_is_synthetic_and_does_not_inherit_credentials(self):
        for path in EXAMPLES.glob("*.py"):
            text = path.read_text()
            self.assertNotIn("os.environ", text)
            self.assertNotIn("sk_live_", text)
            self.assertNotIn("pgr_", text.replace("PGR_", ""))  # keys come from PGR_API_KEY, never the source
            self.assertNotIn("STRIPE", text.upper())
    def test_negative_controls_fail(self):
        script = EXAMPLES / "job_flow.py"
        bad = script.read_text().replace("job.id", "job.missing")
        temp = self._temp_script(bad)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT)}
        result = subprocess.run([sys.executable, str(temp), "http://127.0.0.1:1"], env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
    def _temp_script(self, content):
        path = Path(self.id().replace("/", "_") + ".py"); path.write_text(content)
        self.addCleanup(path.unlink, missing_ok=True); return path

if __name__ == "__main__": unittest.main()
