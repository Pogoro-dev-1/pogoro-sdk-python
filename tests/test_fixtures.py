"""Replays fixture files (HTTP exchanges shaped like the Pogoro API) in order against the SDK.

The fixtures were written from the API reference, not captured from a live server.
"""

import asyncio
import json
import pathlib
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pogoro import Client, PogoroError
from pogoro.aio import AsyncClient

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
JID = "7d1f0c1e-0000-4000-8000-000000000001"


class Replay:
    def __init__(self, name):
        self.steps = json.loads((FIXTURES / name).read_text())
        self.i = 0
        self.errors = []
        self.keys = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _serve(self):
                n = int(self.headers.get("Content-Length") or 0)
                outer.keys.append(self.headers.get("Idempotency-Key"))
                if n:
                    self.rfile.read(n)
                if outer.i >= len(outer.steps):
                    outer.errors.append(f"unexpected extra request {self.command} {self.path}")
                    step = {"status": 500, "body": {"error": {"code": "x", "message": "extra"}}}
                else:
                    step = outer.steps[outer.i]
                    outer.i += 1
                    if (self.command, self.path) != (step["method"], step["path"]):
                        outer.errors.append(f"expected {step['method']} {step['path']}, got {self.command} {self.path}")
                raw = json.dumps(step["body"]).encode()
                self.send_response(step["status"])
                for k, v in step.get("headers", {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = _serve

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()

    def done(self):
        return self.i == len(self.steps) and not self.errors


class FixtureTest(unittest.TestCase):
    def replay(self, name):
        r = Replay(name)
        self.addCleanup(r.close)
        return r

    def test_run_wait_logs_with_retry_and_pagination(self):
        r = self.replay("run_wait_logs.json")
        sleeps = []
        c = Client(r.url, "pgr_u_T", sleep=sleeps.append)
        job = c.run("alpine:3", ["echo"], job_class="cpu-small")
        self.assertEqual(job.status, "queued")
        done = c.wait(job.id, poll=0.5, backoff=2.0)
        self.assertEqual((done.status, done.exit_code, done.running_cost_micros), ("succeeded", 0, 900))
        self.assertEqual("".join(x.text for x in c.logs(job.id, limit=2)), "hello\nworld\ndone\n")
        self.assertEqual(r.errors, [])
        self.assertTrue(r.done())
        # retry sleep for the 503 (Retry-After 0, base 0.5), then one wait poll of 0.5
        self.assertEqual(sleeps, [0.5, 0.5])

    def test_submit_retried_on_429(self):
        r = self.replay("submit_rate_limited.json")
        c = Client(r.url, "t", sleep=lambda s: None)
        self.assertEqual(c.run("alpine:3", ["x"]).id, "7d1f0c1e-0000-4000-8000-000000000002")
        self.assertTrue(r.done())

    def test_submit_retried_on_503_with_the_same_key(self):
        # The first answer was lost; the repeat carries the same key, so the
        # coordinator answers with the job it already made.
        r = self.replay("submit_server_error.json")
        c = Client(r.url, "t", sleep=lambda s: None)
        job = c.run("alpine:3", ["x"])
        self.assertEqual(job.id, "7d1f0c1e-0000-4000-8000-000000000003")
        self.assertTrue(job.replayed)
        self.assertTrue(r.done(), r.errors)
        self.assertEqual(len(r.keys), 2)
        self.assertRegex(r.keys[0], r"^[0-9a-f]{32}$")
        self.assertEqual(r.keys[0], r.keys[1])

    def test_submit_with_retries_exhausted_raises(self):
        r = self.replay("submit_server_error.json")
        r.steps = [r.steps[0]] * 2
        c = Client(r.url, "t", max_retries=1, sleep=lambda s: None)
        with self.assertRaises(PogoroError) as cm:
            c.run("alpine:3", ["x"], idempotency_key="msg-41")
        self.assertEqual(cm.exception.status, 503)
        self.assertEqual(r.keys, ["msg-41", "msg-41"])

    def test_retries_exhausted(self):
        r = self.replay("run_wait_logs.json")
        r.steps = [r.steps[1]] * 3  # three 503s
        c = Client(r.url, "t", max_retries=2, sleep=lambda s: None)
        with self.assertRaises(PogoroError) as cm:
            c.get(JID)
        self.assertEqual(cm.exception.code, "unavailable")
        self.assertEqual(r.i, 3)

    def test_async_variant(self):
        r = self.replay("run_wait_logs.json")

        async def go():
            c = AsyncClient(r.url, "t", sleep=lambda s: None)
            job = await c.run("alpine:3", ["echo"], job_class="cpu-small")
            done = await c.wait(job.id, poll=0.01)
            texts = [x.text async for x in c.logs(job.id, limit=2)]
            return done, texts

        done, texts = asyncio.run(go())
        self.assertEqual(done.status, "succeeded")
        self.assertEqual("".join(texts), "hello\nworld\ndone\n")
        self.assertTrue(r.done(), r.errors)


if __name__ == "__main__":
    unittest.main()
