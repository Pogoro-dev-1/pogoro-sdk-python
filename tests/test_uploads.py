"""Input manifest entries and artifact uploads in parts."""

import base64
import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pogoro import PogoroError, uploads
from pogoro.client import Client

ART = "22222222-0000-4000-8000-000000000001"
SECRET = "X-Amz-Signature=deadbeefsecret"


class PathRules(unittest.TestCase):
    def test_accepts(self):
        for p in ("in/payload.json", "/work/in/payload.json", "a", "/work/a b/c", "/work/" + "x" * 1000, "é/f"):
            self.assertTrue(uploads.input_path_ok(p), p)

    def test_refuses(self):
        for p in ("", "/work", "/work/", "/tmp/x", "/work//x", "a//b", "a/", "/work/a/", "a\\b", "./a", "a/./b",
                  "a/../b", "..", "/work/..", "a\nb", "a\x7fb", "x" * 1001, "/work/" + "é" * 501):
            self.assertFalse(uploads.input_path_ok(p), repr(p))


class JobInput(unittest.TestCase):
    def test_from_data(self):
        self.assertEqual(uploads.job_input("a", "/work/in/x", b"hello"),
                         {"artifact": "a", "path": "/work/in/x", "size": 5,
                          "sha256": "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"})

    def test_from_size_and_digest(self):
        d = "sha256:" + "AB" * 32
        self.assertEqual(uploads.job_input("a", "in/x", size=0, sha256=d),
                         {"artifact": "a", "path": "in/x", "size": 0, "sha256": "ab" * 32})

    def test_without_bytes_is_plain(self):
        self.assertEqual(uploads.job_input("a", "/work/x"), {"artifact": "a", "path": "/work/x"})

    def test_a_path_the_rules_refuse_has_no_manifest(self):
        self.assertEqual(uploads.job_input("a", "/work/./x", b"hi"), {"artifact": "a", "path": "/work/./x"})

    def test_both_or_neither(self):
        with self.assertRaises(ValueError):
            uploads.job_input("a", "x", size=3)
        with self.assertRaises(ValueError):
            uploads.job_input("a", "x", sha256="ab" * 32)
        with self.assertRaises(ValueError):
            uploads.job_input("a", "x", size=3, sha256="zz")

    def test_failure_reasons(self):
        self.assertEqual(uploads.FAILURE_INPUT_DIGEST_MISMATCH, "input_digest_mismatch")
        self.assertEqual(uploads.FAILURE_EGRESS_GATEWAY_PREFIX, "egress_gateway_unavailable:")


class Storage:
    """A coordinator and object store for artifact uploads, in parts or whole."""

    def __init__(self, above=0, part_size=4, fail_puts=None, plan=None):
        self.above, self.part_size, self.plan = above, part_size, plan
        self.fail_puts = dict(fail_puts or {})  # part number -> how many PUTs of it fail
        self.actions, self.single, self.parts, self.completed = [], None, {}, None
        self.urls, self.put_headers = [], []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj=None, headers=None):
                raw = json.dumps(obj).encode() if obj is not None else b""
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")
                base = f"http://127.0.0.1:{self.server.server_port}"
                if self.path == "/v1/artifacts":
                    ans = {"id": ART, "put_url": base + "/put/whole?" + SECRET, "headers": {"x-amz-meta-t": "1"}}
                    if outer.above:
                        ans["multipart_above_bytes"] = outer.above
                    return self._send(201, ans)
                if self.path == f"/v1/artifacts/{ART}/complete":
                    outer.completed = body
                    return self._send(200, {"id": ART})
                if self.path == f"/v1/artifacts/{ART}/multipart":
                    outer.actions.append(body)
                    size = body["size_bytes"]
                    if body["action"] == "start":
                        count = (size + outer.part_size - 1) // outer.part_size
                        return self._send(200, outer.plan or {"upload_id": "up1", "part_size": outer.part_size,
                                                              "part_count": count})
                    if body["action"] == "parts":
                        out = []
                        for p in body["parts"]:
                            n = p["number"]
                            ln = min(outer.part_size, size - (n - 1) * outer.part_size)
                            url = f"{base}/part/{n}/{len(outer.urls)}?{SECRET}"
                            outer.urls.append(url)
                            out.append({"number": n, "sha256": p["sha256"], "url": url,
                                        "headers": {"content-length": str(ln), "x-amz-checksum-sha256": p["sha256"]}})
                        return self._send(200, {"parts": out})
                    return self._send(200, {})
                return self._send(404, {"error": {"code": "not_found", "message": self.path}})

            def do_PUT(self):
                data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path.startswith("/put/whole"):
                    outer.single = data
                    return self._send(200)
                n = int(self.path.split("/")[2])
                outer.put_headers.append(dict(self.headers))
                want = self.headers.get("x-amz-checksum-sha256")
                if want != base64.b64encode(hashlib.sha256(data).digest()).decode():
                    return self._send(400)
                if outer.fail_puts.get(n, 0) > 0:
                    outer.fail_puts[n] -= 1
                    return self._send(500)
                outer.parts[n] = data
                return self._send(200, headers={"ETag": f'"etag-{n}"'})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.client = Client(f"http://127.0.0.1:{self.srv.server_port}", "pgr_test_token", max_retries=0)

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()

    def joined(self):
        return b"".join(self.parts[n] for n in sorted(self.parts))


class Uploads(unittest.TestCase):
    def store(self, **kw):
        s = Storage(**kw)
        self.addCleanup(s.close)
        return s

    def test_single_put_when_multipart_is_off(self):
        s = self.store()
        data = b"0123456789"
        self.assertEqual(s.client.upload_artifact("p", "n", data), ART)
        self.assertEqual(s.single, data)
        self.assertEqual(s.actions, [])
        self.assertEqual(s.completed, {"digest": "sha256:" + hashlib.sha256(data).hexdigest(), "size_bytes": 10})

    def test_single_put_at_or_below_the_threshold(self):
        s = self.store(above=10)
        s.client.upload_artifact("p", "n", b"0123456789")
        self.assertEqual(s.single, b"0123456789")
        self.assertEqual(s.actions, [])

    def test_in_parts_above_the_threshold(self):
        s = self.store(above=5, part_size=4)
        data = b"0123456789"
        s.client.upload_artifact("p", "n", data)
        self.assertIsNone(s.single)
        self.assertEqual(s.joined(), data)
        self.assertEqual([len(s.parts[n]) for n in (1, 2, 3)], [4, 4, 2])
        self.assertEqual([a["action"] for a in s.actions], ["start", "parts", "parts", "parts", "complete"])
        self.assertTrue(all(a["size_bytes"] == 10 for a in s.actions))
        done = s.actions[-1]
        self.assertEqual(done["upload_id"], "up1")
        self.assertEqual([(p["number"], p["etag"]) for p in done["parts"]],
                         [(1, '"etag-1"'), (2, '"etag-2"'), (3, '"etag-3"')])
        self.assertEqual(done["parts"][0]["sha256"], base64.b64encode(hashlib.sha256(b"0123").digest()).decode())
        self.assertTrue(all(len(a.get("parts") or []) <= uploads.MULTIPART_MAX_PARTS_PER_REQUEST for a in s.actions))
        # Every part PUT carries the signed headers and never the API token.
        for h in s.put_headers:
            self.assertNotIn("Authorization", h)
        self.assertEqual(s.completed["size_bytes"], 10)

    def test_upload_file_in_parts(self):
        s = self.store(above=1, part_size=3)
        data = os.urandom(11)
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
        self.addCleanup(os.unlink, f.name)
        s.client.upload_file("p", "n", f.name)
        self.assertEqual(s.joined(), data)
        self.assertEqual(s.completed, {"digest": "sha256:" + hashlib.sha256(data).hexdigest(), "size_bytes": 11})

    def test_upload_file_whole(self):
        s = self.store()
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"abc")
        self.addCleanup(os.unlink, f.name)
        s.client.upload_file("p", "n", f.name)
        self.assertEqual(s.single, b"abc")

    def test_a_failed_part_is_retried_with_a_fresh_url(self):
        s = self.store(above=1, part_size=4, fail_puts={2: 2})
        s.client.upload_artifact("p", "n", b"0123456789")
        self.assertEqual(s.joined(), b"0123456789")
        self.assertEqual(len([u for u in s.urls if "/part/2/" in u]), 3)
        self.assertEqual(len(set(s.urls)), len(s.urls))
        self.assertEqual(s.actions[-1]["action"], "complete")

    def test_three_failures_abort_without_the_url(self):
        s = self.store(above=1, part_size=4, fail_puts={2: 3})
        with self.assertRaises(PogoroError) as cm:
            s.client.upload_artifact("p", "n", b"0123456789")
        self.assertIn("multipart part 2", str(cm.exception))
        self.assertNotIn(SECRET, str(cm.exception))
        self.assertNotIn("127.0.0.1", str(cm.exception))
        self.assertEqual(s.actions[-1], {"action": "abort", "size_bytes": 10, "upload_id": "up1"})
        self.assertIsNone(s.completed)

    def test_a_plan_that_does_not_fit_is_refused(self):
        s = self.store(above=1, plan={"upload_id": "up1", "part_size": 4, "part_count": 2})
        with self.assertRaises(PogoroError):
            s.client.upload_artifact("p", "n", b"0123456789")
        self.assertIsNone(s.completed)


class UploadParts(unittest.TestCase):
    """upload_parts with stand-ins for the coordinator and the store."""

    def run_parts(self, body, size, fail=None):
        calls, puts = [], []

        def sign(req):
            calls.append(req)
            if req["action"] == "start":
                return {"upload_id": "u", "part_size": 4, "part_count": (req["size_bytes"] + 3) // 4}
            if req["action"] == "parts":
                p = req["parts"][0]
                return {"parts": [{"number": p["number"], "url": "https://store/x?" + SECRET, "headers": {}}]}
            return {}

        def put(url, headers, part):
            puts.append(part)
            if fail:
                raise uploads.UploadError("PUT status 503")
            return "e"

        err = None
        try:
            uploads.upload_parts(sign, put, body, size)
        except Exception as e:  # noqa: BLE001
            err = e
        return calls, puts, err

    def test_body_longer_than_declared_aborts(self):
        calls, _, err = self.run_parts(io.BytesIO(b"123456789"), 8)
        self.assertIsInstance(err, uploads.UploadError)
        self.assertIn("larger", str(err))
        self.assertEqual(calls[-1]["action"], "abort")

    def test_body_shorter_than_declared_aborts(self):
        calls, _, err = self.run_parts(io.BytesIO(b"1234567"), 8)
        self.assertIsInstance(err, uploads.UploadError)
        self.assertEqual(calls[-1]["action"], "abort")

    def test_errors_never_hold_the_url(self):
        calls, puts, err = self.run_parts(io.BytesIO(b"12345678"), 8, fail=True)
        self.assertEqual(len(puts), uploads.PART_PUT_ATTEMPTS)
        self.assertNotIn(SECRET, str(err))
        self.assertEqual(calls[-1]["action"], "abort")

    def test_size_must_be_positive(self):
        with self.assertRaises(uploads.UploadError):
            uploads.upload_parts(lambda r: {}, lambda u, h, p: "e", io.BytesIO(b""), 0)

    def test_multipart_wanted(self):
        self.assertFalse(uploads.multipart_wanted(None, 10))
        self.assertFalse(uploads.multipart_wanted(0, 10))
        self.assertFalse(uploads.multipart_wanted(10, 10))
        self.assertTrue(uploads.multipart_wanted(10, 11))


if __name__ == "__main__":
    unittest.main()
