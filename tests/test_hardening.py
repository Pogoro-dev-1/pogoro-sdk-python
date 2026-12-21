"""Transport and lifecycle hardening: redirects, pickling, Retry-After, response
checks, quoting, waits through passing failures, storage transfers, the async
client and relay delivery bounds."""

import asyncio
import copy
import hashlib
import importlib.util
import inspect
import io
import json
import os
import pickle
import socket
import ssl
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import pogoro
from pogoro import Client, PogoroError, WaitTimeout, relay, toolkit
from pogoro import client as C
from pogoro.aio import AsyncClient

TOKEN = "pgr_TEST_SECRET_TOKEN"


class Other(BaseHTTPRequestHandler):
    """A server on another port: it records every request it gets."""
    seen = []

    def log_message(self, *a):
        pass

    def _any(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            self.rfile.read(n)
        Other.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "method": self.command})
        raw = b'{"jobs": []}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_GET = do_POST = do_PUT = _any


class Api(BaseHTTPRequestHandler):
    """The coordinator: answers from `routes` ({(method, path): [steps]}); a step
    is (status, body, headers), raw bytes, "drop", or a callable(handler)."""
    routes = {}
    seen = []

    def log_message(self, *a):
        pass

    def _send(self, code, obj, headers=None):
        raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _any(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = raw  # an upload's bytes
        path = self.path.split("?")[0]
        Api.seen.append({"method": self.command, "path": path, "raw_path": self.path,
                         "key": self.headers.get("Idempotency-Key"), "body": body,
                         "auth": self.headers.get("Authorization")})
        steps = Api.routes.get((self.command, path))
        if steps is None:
            return self._send(404, {"error": {"code": "not_found", "message": "no"}})
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if step == "drop":
            self.close_connection = True
            self.connection.close()
            return None
        if callable(step):
            return step(self)
        return self._send(*step)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _any


def job(status="running", jid="j1", **extra):
    return 200, dict({"id": jid, "status": status, "image": "img"}, **extra), None


def err(status, code, message="x", **extra):
    return status, {"error": dict({"code": code, "message": message, "details": {}}, **extra)}, None


class Quiet(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass  # a client that stops reading (the size cap) is expected here


class Servers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = Quiet(("127.0.0.1", 0), Api)
        cls.other = Quiet(("127.0.0.1", 0), Other)
        for s in (cls.api, cls.other):
            threading.Thread(target=s.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.api.server_port}"
        cls.other_url = f"http://localhost:{cls.other.server_port}"

    @classmethod
    def tearDownClass(cls):
        for s in (cls.api, cls.other):
            s.shutdown()
            s.server_close()

    def setUp(self):
        Api.routes, Api.seen, Other.seen = {}, [], []
        self.sleeps = []
        self.c = Client(self.url, TOKEN, sleep=self.sleeps.append, max_retries=2, retry_base=0.01, retry_max=2.0)

    def cancels(self):
        return [s["path"] for s in Api.seen if s["path"].endswith("/cancel")]


class Redirects(Servers):
    def test_api_redirects_are_refused_and_never_followed(self):
        for code in (301, 302, 303, 307, 308):
            Other.seen = []
            Api.routes = {("GET", "/v1/jobs"): [(code, b"", {"Location": self.other_url + "/steal"})]}
            with self.assertRaises(PogoroError) as cm:
                self.c.list()
            self.assertEqual(cm.exception.code, "redirect_refused", code)
            self.assertIn("localhost", cm.exception.message)
            self.assertEqual(Other.seen, [], code)  # nothing, least of all the key, went there

    def test_a_redirected_submit_is_refused_too(self):
        Api.routes = {("POST", "/v1/jobs"): [(307, b"", {"Location": self.other_url + "/v1/jobs"})]}
        with self.assertRaises(PogoroError) as cm:
            self.c.run("echo hi")
        self.assertEqual(cm.exception.code, "redirect_refused")
        self.assertEqual(Other.seen, [])

    def test_authorization_is_an_unredirected_header(self):
        got = {}

        def capture(req, timeout=None):
            got["req"] = req
            raise urllib.error.URLError("stop")
        with mock.patch.object(C._OPENER, "open", capture):
            with self.assertRaises(PogoroError):
                Client(self.url, TOKEN, max_retries=0).whoami()
        req = got["req"]
        self.assertEqual(req.unredirected_hdrs.get("Authorization"), "Bearer " + TOKEN)
        self.assertNotIn("Authorization", req.headers)


class Pickling(unittest.TestCase):
    def test_plain_pickle_refuses_a_client(self):
        c = Client("https://pogoro.example", TOKEN)
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            with self.assertRaises(TypeError) as cm:
                pickle.dumps(c, protocol=proto)
            self.assertIn("pogoro.Client() inside the function", str(cm.exception))
        with self.assertRaises(TypeError):
            pickle.dumps(AsyncClient("https://pogoro.example", TOKEN))
        with self.assertRaises(TypeError):
            pickle.dumps({"nested": [c]})

    def test_copy_still_works_and_repr_hides_the_key(self):
        c = Client("https://pogoro.example", TOKEN)
        self.assertEqual(copy.copy(c).base_url, c.base_url)
        self.assertEqual(copy.deepcopy(c).base_url, c.base_url)
        self.assertNotIn(TOKEN, repr(c))
        self.assertNotIn(TOKEN, repr(AsyncClient("https://pogoro.example", TOKEN)))

    @unittest.skipIf(importlib.util.find_spec("cloudpickle") is None, "needs cloudpickle")
    def test_cloudpickle_refuses_a_client_in_a_closure_or_an_argument(self):
        import cloudpickle
        from pogoro.remote import build_payload
        c = Client("https://pogoro.example", TOKEN)

        def closure(x):
            return c.base_url

        def takes(client):
            return client.base_url
        with self.assertRaises(TypeError):
            cloudpickle.dumps(closure)
        with self.assertRaises(TypeError):
            build_payload(closure, (1,), {}, serializer="cloudpickle")
        with self.assertRaises(TypeError):
            build_payload(takes, (c,), {}, serializer="auto")


class Answers(Servers):
    def test_retry_after_is_clamped_and_bad_values_ignored(self):
        for v in ("nan", "inf", "-inf", "-1", "abc", "Wed, 21 Oct 2015 07:28:00 GMT", ""):
            self.assertIsNone(C._retry_after(v), v)
        self.assertEqual(C._retry_after("3"), 3.0)
        Api.routes = {("GET", "/v1/jobs"): [(503, {"error": {"code": "busy", "message": "x"}}, {"Retry-After": "86400"}),
                                            (200, {"jobs": []}, None)]}
        self.c.list()
        self.assertEqual(len(self.sleeps), 1)
        self.assertLessEqual(self.sleeps[0], self.c.retry_max)

    def test_a_2xx_that_is_not_json_raises_pogoro_error(self):
        Api.routes = {("GET", "/v1/jobs"): [(200, b"<html>captive portal</html>", None)]}
        with self.assertRaises(PogoroError) as cm:
            self.c.list()
        self.assertEqual(cm.exception.code, "invalid_response")

    def test_answers_are_capped(self):
        Api.routes = {("GET", "/v1/jobs"): [(200, b'{"jobs": []}' + b" " * 2048, None)]}
        with mock.patch.object(C, "MAX_RESPONSE_BYTES", 1024):
            with self.assertRaises(PogoroError) as cm:
                self.c.list()
        self.assertEqual(cm.exception.code, "response_too_large")

    def test_socket_timeout_is_a_passing_failure_and_retried(self):
        calls = []
        real = C._OPENER.open

        def flaky(req, timeout=None):
            calls.append(1)
            if len(calls) == 1:
                raise socket.timeout("timed out")  # not a TimeoutError on Python 3.9
            return real(req, timeout=timeout)
        Api.routes = {("GET", "/v1/jobs"): [(200, {"jobs": []}, None)]}
        with mock.patch.object(C._OPENER, "open", flaky):
            self.assertEqual(self.c.list(), [])
        self.assertEqual(len(calls), 2)

    def test_a_certificate_that_does_not_verify_is_not_retried(self):
        calls = []

        def bad_cert(req, timeout=None):
            calls.append(1)
            raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "certificate verify failed"))
        with mock.patch.object(C._OPENER, "open", bad_cert):
            with self.assertRaises(PogoroError) as cm:
                self.c.list()
        self.assertEqual(cm.exception.code, "tls")
        self.assertFalse(C._transient(cm.exception))
        self.assertEqual(len(calls), 1)

    def test_ids_are_quoted_in_paths(self):
        Api.routes = {}
        for call in (lambda: self.c.get("../keys"), lambda: self.c.cancel("a/b?c"),
                     lambda: list(self.c.logs("x#y")), lambda: self.c.put_secret("p/1", "N", "v")):
            with self.assertRaises(PogoroError):
                call()
        paths = [s["raw_path"].split("?")[0] for s in Api.seen]
        self.assertEqual(paths, ["/v1/jobs/..%2Fkeys", "/v1/jobs/a%2Fb%3Fc/cancel", "/v1/jobs/x%23y/logs",
                                 "/v1/projects/p%2F1/secrets/N"])


class Waits(Servers):
    def test_wait_goes_on_through_passing_failures(self):
        Api.routes = {("GET", "/v1/jobs/j1"): ["drop", "drop", "drop",
                                               err(503, "unavailable"), err(503, "unavailable"), err(503, "unavailable"),
                                               err(429, "rate_limited"), err(429, "rate_limited"), err(429, "rate_limited"),
                                               job("succeeded")]}
        got = self.c.wait("j1", timeout=60, poll=0.01)
        self.assertEqual(got.status, "succeeded")
        self.assertEqual(self.cancels(), [])

    def test_wait_raises_wait_timeout_when_failures_outlast_the_deadline(self):
        Api.routes = {("GET", "/v1/jobs/j1"): [err(503, "unavailable")]}
        c = Client(self.url, TOKEN, sleep=lambda s: time.sleep(0.001), max_retries=0)
        with self.assertRaises(WaitTimeout):
            c.wait("j1", timeout=0.05, poll=0.01)

    def test_follow_does_not_cancel_on_a_passing_failure(self):
        Api.routes = {("GET", "/v1/jobs/j1"): ["drop", "drop", "drop", job("succeeded")],
                      ("GET", "/v1/jobs/j1/logs"): [(200, {"chunks": [], "next_seq": 0}, None)]}
        r = self.c.follow("j1", timeout=60)
        self.assertTrue(r.ok)
        self.assertEqual(self.cancels(), [])

    def test_follow_raises_401_404_without_cancelling(self):
        for status, code in ((401, "unauthorized"), (403, "forbidden"), (404, "not_found")):
            Api.seen = []
            Api.routes = {("GET", "/v1/jobs/j1"): [err(status, code)]}
            with self.assertRaises(PogoroError) as cm:
                self.c.follow("j1", timeout=60)
            self.assertEqual(cm.exception.status, status)
            self.assertEqual(self.cancels(), [])

    def test_follow_cancels_on_the_deadline_and_on_an_interrupt(self):
        Api.routes = {("GET", "/v1/jobs/j1"): [job("running")],
                      ("GET", "/v1/jobs/j1/logs"): [(200, {"chunks": [], "next_seq": 0}, None)],
                      ("POST", "/v1/jobs/j1/cancel"): [(202, {}, None)]}
        c = Client(self.url, TOKEN, sleep=lambda s: None)
        with self.assertRaises(WaitTimeout):
            c.follow("j1", timeout=0)
        self.assertEqual(self.cancels(), ["/v1/jobs/j1/cancel"])
        Api.seen = []

        def interrupt(_s):
            raise KeyboardInterrupt
        c = Client(self.url, TOKEN, sleep=interrupt)
        with self.assertRaises(KeyboardInterrupt):
            c.follow("j1", timeout=60)
        self.assertEqual(self.cancels(), ["/v1/jobs/j1/cancel"])

    def test_run_many_rides_out_one_items_passing_failure(self):
        state = {"n": 0}
        lock = threading.Lock()

        def submit(h):
            with lock:
                state["n"] += 1
                n = state["n"]
            key = h.headers.get("Idempotency-Key")
            if key == "flaky" and n < 6:
                return h._send(503, {"error": {"code": "unavailable", "message": "x"}})
            return h._send(201, {"id": "j-" + key, "status": "queued", "image": "i"})

        def status(h):
            return h._send(200, {"id": h.path.split("/")[3], "status": "succeeded", "image": "i"})
        Api.routes = {("POST", "/v1/jobs"): [submit]}
        for k in ("flaky", "ok-1", "ok-2"):
            Api.routes[("GET", f"/v1/jobs/j-{k}")] = [status]
            Api.routes[("GET", f"/v1/jobs/j-{k}/logs")] = [(200, {"chunks": [], "next_seq": 0}, None)]
        c = Client(self.url, TOKEN, sleep=lambda s: None, max_retries=0)
        rs = c.run_many([{"command": "a", "idempotency_key": "flaky"}, {"command": "b", "idempotency_key": "ok-1"},
                         {"command": "c", "idempotency_key": "ok-2"}], parallel=3, timeout=30)
        self.assertTrue(all(r.ok for r in rs))
        self.assertEqual(self.cancels(), [])
        keys = [s["key"] for s in Api.seen if s["path"] == "/v1/jobs" and s["method"] == "POST"]
        self.assertGreater(keys.count("flaky"), 1)  # sent again, under the same key


class Storage(Servers):
    def test_storage_needs_https_and_never_takes_authorization(self):
        c = Client("https://pogoro.example", TOKEN)
        with self.assertRaises(PogoroError) as cm:
            c._raw(urllib.request.Request("http://bucket.example/obj"))
        self.assertEqual(cm.exception.code, "insecure_storage_url")
        req = urllib.request.Request("https://bucket.example/obj")
        req.add_header("Authorization", "Bearer x")
        with self.assertRaises(PogoroError) as cm:
            c._raw(req)
        self.assertEqual(cm.exception.code, "invalid_request")

    def test_presigned_transfers_use_the_transfer_timeout_and_no_key(self):
        c = Client(self.url, TOKEN, timeout=3.0, transfer_timeout=123.0)
        got = {}
        real = C._STORAGE_OPENER.open

        def spy(req, timeout=None):
            got["timeout"], got["auth"] = timeout, req.get_header("Authorization")
            return real(req, timeout=timeout)
        with mock.patch.object(C._STORAGE_OPENER, "open", spy):
            c._raw(urllib.request.Request(self.other_url + "/obj"))  # loopback http is allowed
        self.assertEqual(got, {"timeout": 123.0, "auth": None})
        self.assertIsNone(Other.seen[-1]["auth"])
        self.assertEqual(Client(self.url, TOKEN).transfer_timeout, C.TRANSFER_TIMEOUT)

    def test_storage_redirects_are_refused(self):
        Api.routes = {("GET", "/blob"): [(307, b"", {"Location": self.other_url + "/obj"})],
                      ("PUT", "/blob"): [(307, b"", {"Location": self.other_url + "/obj"})]}
        with self.assertRaises(PogoroError) as cm:
            self.c._raw(urllib.request.Request(self.url + "/blob"))
        self.assertEqual(cm.exception.code, "redirect_refused")
        with self.assertRaises(PogoroError) as cm:
            self.c._raw(urllib.request.Request(self.url + "/blob", data=b"x", method="PUT"))
        self.assertEqual(cm.exception.code, "redirect_refused")
        self.assertEqual(Other.seen, [])

    def test_a_put_gets_a_long_timeout_scaled_to_its_size(self):
        got = []

        def spy(req, timeout=None):
            got.append(timeout)
            raise urllib.error.URLError("stop")
        with mock.patch.object(C._STORAGE_OPENER, "open", spy):
            for size in (10, 2000 << 20):
                req = urllib.request.Request("https://bucket.example/o", data=b"", method="PUT")
                req.add_header("Content-Length", str(size))
                with self.assertRaises(PogoroError):
                    Client("https://pogoro.example", TOKEN)._raw(req)
        self.assertEqual(got[0], C.PUT_TIMEOUT)
        self.assertEqual(got[1], 2000.0)

    def test_download_file_streams_to_a_path(self):
        blob = os.urandom(3 << 20)

        def serve(h):
            h.send_response(200)
            h.send_header("Content-Length", str(len(blob)))
            h.end_headers()
            h.wfile.write(blob)
        Api.routes = {("GET", "/v1/artifacts/a1"): [(200, {"id": "a1", "size_bytes": len(blob),
                                                            "digest": "sha256:" + hashlib.sha256(blob).hexdigest()}, None)],
                      ("GET", "/v1/artifacts/a1/get"): [(200, {"url": self.url + "/blob"}, None)],
                      ("GET", "/blob"): [serve]}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.bin")
            self.assertEqual(self.c.download_file("a1", path), len(blob))
            with open(path, "rb") as f:
                self.assertEqual(f.read(), blob)
            self.assertEqual(os.listdir(d), ["out.bin"])
        self.assertIsNone([s for s in Api.seen if s["path"] == "/blob"][0]["auth"])
        with self.assertRaises(PogoroError) as cm:
            self.c.download_artifact("a1", max_bytes=1024)
        self.assertEqual(cm.exception.code, "response_too_large")

    def test_list_artifacts_filters_by_project(self):
        Api.routes = {("GET", "/v1/artifacts"): [(200, {"artifacts": [
            {"id": "1", "name": "a", "project_id": "p1"}, {"id": "2", "name": "a", "project_id": "p2"}]}, None)]}
        self.assertEqual([a["id"] for a in self.c.list_artifacts()], ["1", "2"])
        self.assertEqual([a["id"] for a in self.c.list_artifacts(project_id="p2")], ["2"])
        self.assertEqual(self.c.find_artifact("p2", "a"), "2")


class Toolkit(unittest.TestCase):
    def test_tool_client_refuses_plain_http(self):
        env = {"PGR_TOOL_TOKEN": "pgr_t", "PGR_SERVER": "http://pogoro.example"}
        with self.assertRaises(ValueError):
            toolkit.client(env)


class Async(Servers):
    def test_async_client_has_every_public_client_method(self):
        sync = {n for n, _ in inspect.getmembers(Client, inspect.isfunction) if not n.startswith("_")}
        asyn = {n for n, _ in inspect.getmembers(AsyncClient, inspect.isfunction) if not n.startswith("_")}
        self.assertEqual(sync - asyn, set())

    def test_async_follow_waits_out_failures_and_cancels_when_the_task_is(self):
        Api.routes = {("GET", "/v1/jobs/j1"): ["drop", "drop", "drop", job("succeeded")],
                      ("GET", "/v1/jobs/j1/logs"): [(200, {"chunks": [], "next_seq": 0}, None)]}
        ac = AsyncClient(self.url, TOKEN, sleep=lambda s: None)
        r = asyncio.run(ac.follow("j1", timeout=30))
        self.assertTrue(r.ok)
        self.assertEqual(self.cancels(), [])

        Api.seen = []
        Api.routes = {("GET", "/v1/jobs/j1"): [job("running")],
                      ("GET", "/v1/jobs/j1/logs"): [(200, {"chunks": [], "next_seq": 0}, None)],
                      ("POST", "/v1/jobs/j1/cancel"): [(202, {}, None)]}

        async def cancel_soon():
            t = asyncio.ensure_future(ac.follow("j1", timeout=60))
            await asyncio.sleep(0.3)
            t.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t
        asyncio.run(cancel_soon())
        self.assertEqual(self.cancels(), ["/v1/jobs/j1/cancel"])


class RelayDelivery(unittest.TestCase):
    def transfer(self, mode):
        t = relay.Transfer(relay.TRANSPORT_RELAY, mode, [], "p")
        t.relay = True
        return t

    def test_an_interrupted_delivery_cancels_the_job(self):
        client = mock.Mock()
        t = self.transfer(relay.INPUTS_DURABLE)
        with mock.patch.object(relay._Sender, "send", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                t.deliver(client, pogoro.Job(id="j9", status="queued", image="i"))
        client._cancel_quietly.assert_called_once_with("j9")

    def test_a_failed_delivery_names_and_cancels_the_job(self):
        client = mock.Mock()
        t = self.transfer(relay.INPUTS_DIRECT)
        with mock.patch.object(relay._Sender, "send", side_effect=PogoroError(0, "inputs_unavailable", "x")):
            with self.assertRaises(PogoroError) as cm:
                t.deliver(client, pogoro.Job(id="j9", status="queued", image="i"))
        self.assertEqual(cm.exception.details["job_id"], "j9")
        client._cancel_quietly.assert_called_once_with("j9")

    def test_the_delivery_deadline_is_bounded(self):
        client = mock.Mock()
        t = self.transfer(relay.INPUTS_DURABLE)
        t.ranked = ["r1"]
        past = time.monotonic() - 1
        self.assertEqual(relay._Sender(client, t, past).send("j1"), relay.TRANSPORT_STORE)
        t.mode = relay.INPUTS_DIRECT
        with self.assertRaises(PogoroError) as cm:
            relay._Sender(client, t, past).send("j1")
        self.assertEqual(cm.exception.code, "relay_timeout")

    def test_relay_streams_drop_when_nothing_moves_either_way(self):
        async def go():
            r = asyncio.StreamReader()
            s = relay._Stream(r, mock.Mock())
            s.idle = 0.2
            # Bytes arriving keep a read alive past `idle`...
            async def feed():
                for _ in range(4):
                    await asyncio.sleep(0.1)
                    r.feed_data(b"x")
            feeder = asyncio.ensure_future(feed())
            for _ in range(4):
                self.assertEqual(await s.read_exactly(1), b"x")
            await feeder
            # ...and a stream where nothing moves is dropped.
            with self.assertRaises(relay.RelayError):
                await s.read_exactly(1)
        asyncio.run(go())
        self.assertEqual(relay.DELIVERY_TIMEOUT_S, 6 * 3600)

    def test_the_idle_timer_starts_after_a_slow_join(self):
        async def go():
            r = asyncio.StreamReader()
            w = mock.Mock()
            w.drain = mock.AsyncMock()
            s = relay._Stream(r, w)
            s.idle = 0.2

            async def joined_late():
                await asyncio.sleep(0.4)  # longer than `idle`, within the join wait
                r.feed_data(b"\x00")  # the relay's status: joined
            late = asyncio.ensure_future(joined_late())
            await relay.join(s, b"t", wait=2)
            await late
            r.feed_data(b"y")
            self.assertEqual(await s.read_exactly(1), b"y")
        asyncio.run(go())


if __name__ == "__main__":
    unittest.main()
