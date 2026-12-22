"""Regression tests from the adversarial review of 0.5.1: cut-off bodies,
garbled job answers, setup job bookkeeping, redelivery, relay and async
cancels, deadlines, bounded output and run_many's stop rules."""

import asyncio
import hashlib
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

from pogoro import Client, PogoroError, WaitTimeout, relay
from pogoro import client as C
from pogoro.aio import AsyncClient
from pogoro.client import IdempotencyKeyReused, KeyLimitExceeded, _Tail, setup_idempotency_key
from pogoro.models import Job

from tests._coordinator import serve, stop

TOK = "pgr_TEST_ADVERSARIAL"


def raw_server(payload, test):
    """A server that answers every connection with exactly `payload`."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(16)
    test.addCleanup(s.close)

    def loop():
        while True:
            try:
                conn, _ = s.accept()
            except OSError:
                return
            with conn:
                conn.recv(65536)
                conn.sendall(payload)
    threading.Thread(target=loop, daemon=True).start()
    return f"http://127.0.0.1:{s.getsockname()[1]}"


class Coordinator(unittest.TestCase):
    def setUp(self):
        self.srv, self.st, self.base = serve()
        self.addCleanup(stop, self.srv)

    def client(self, **kw):
        kw.setdefault("max_retries", 0)
        kw.setdefault("retry_base", 0.01)
        return Client(self.base, TOK, **kw)

    def cancels(self, jid=None):
        return [s["p"] for s in self.st.seen if s["m"] == "POST" and s["p"].endswith("/cancel")
                and (jid is None or s["p"] == f"/v1/jobs/{jid}/cancel")]

    def setup_jobs(self):
        return [j for j in self.st.jobs.values()
                if any(str(o.get("artifact", "")).startswith("pgr-pkgs") for o in j["body"].get("outputs") or [])]

    def gpu_jobs(self):
        return [j for j in self.st.jobs.values() if str(j["body"].get("class", "")).startswith("gpu")]


class CutOffBodies(Coordinator):
    def test_an_api_answer_shorter_than_its_length_is_a_connection_error(self):
        base = raw_server(b'HTTP/1.1 200 OK\r\nContent-Length: 50\r\nContent-Type: application/json\r\n'
                          b'Connection: close\r\n\r\n{"id": "x"}', self)
        with self.assertRaises(PogoroError) as cm:
            Client(base, TOK, max_retries=0).whoami()
        self.assertEqual(cm.exception.code, "connection")

    def blob(self, payload, record):
        url = raw_server(payload, self)
        self.st.hooks[("GET", "/v1/artifacts/a1/get")] = lambda h, b: (200, {"url": url + "/blob"}, {})
        self.st.hooks[("GET", "/v1/artifacts/a1")] = lambda h, b: (200, dict(record, id="a1"), {})

    def test_cut_off_downloads_are_refused(self):
        full = b"A" * 1000
        rec = {"size_bytes": 1000, "digest": "sha256:" + hashlib.sha256(full).hexdigest()}
        self.blob(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\nConnection: close\r\n\r\n" + full[:400], rec)
        c = self.client()
        for call in (lambda: c.download_artifact("a1"), lambda: c.download_artifact("a1", max_bytes=1 << 20)):
            with self.assertRaises(PogoroError) as cm:
                call()
            self.assertEqual(cm.exception.code, "connection")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(PogoroError) as cm:
                c.download_file("a1", os.path.join(d, "out"))
            self.assertEqual(cm.exception.code, "connection")
            self.assertEqual(os.listdir(d), [])  # no partial file left behind

    def test_download_file_checks_the_listed_size_and_digest(self):
        data = b"hello world"
        good = "sha256:" + hashlib.sha256(data).hexdigest()
        ok = b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\n" + data
        c = self.client()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out")
            self.blob(ok, {"size_bytes": 11, "digest": good})
            self.assertEqual(c.download_file("a1", path), 11)
            for rec, code in (({"size_bytes": 12, "digest": good}, "size_mismatch"),
                              ({"size_bytes": 11, "digest": "sha256:" + "0" * 64}, "digest_mismatch"),
                              ({}, "invalid_response"), ({"digest": "md5:abc"}, "invalid_response")):
                if os.path.exists(path):
                    os.unlink(path)
                self.blob(ok, rec)
                with self.assertRaises(PogoroError) as cm:
                    c.download_file("a1", path)
                self.assertEqual(cm.exception.code, code, rec)
                self.assertEqual(os.listdir(d), [], rec)
            # Only a size, or only a digest, is enough to check.
            self.blob(ok, {"size_bytes": 11})
            self.assertEqual(c.download_file("a1", path), 11)

    def test_a_chunked_body_needs_no_length(self):
        body = b"".join(b"%x\r\n%s\r\n" % (5, b"x" * 5) for _ in range(3)) + b"0\r\n\r\n"
        self.blob(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n" + body,
                  {"size_bytes": 15})
        self.assertEqual(self.client().download_artifact("a1", max_bytes=100), b"x" * 15)


class GarbledJobAnswers(Coordinator):
    def job(self):
        _, job, _ = self.st.submit("k-%f" % time.time(), {"image": "x", "command": ["y"]})
        job["status"] = "running"
        return job["id"]

    def test_get_raises_invalid_response_for_a_malformed_job(self):
        jid = self.job()
        c = self.client()
        for raw in (b"", b"null", b"[]", b'{"status": "running"}', b'{"id": "x", "status": 3}',
                    b'{"id": "x", "status": "running", "running_cost_micros": "abc"}'):
            self.st.hooks[("GET", f"/v1/jobs/{jid}")] = (lambda r: (lambda h, b: (200, r, {})))(raw)
            with self.assertRaises(PogoroError) as cm:
                c.get(jid)
            self.assertEqual(cm.exception.code, "invalid_response", raw)
        self.st.hooks.clear()
        self.assertEqual(c.get(jid).status, "running")  # image is optional

    def test_follow_waits_out_garbled_answers_and_cancels_nothing(self):
        jid = self.job()
        answers = [b"", b"null", b"[]", b"<html>portal</html>", b'{"id": 1}']

        def garbled(h, b):
            if answers:
                return 200, answers.pop(0), {}
            return None
        self.st.hooks[("GET", f"/v1/jobs/{jid}")] = garbled
        threading.Timer(0.5, lambda: self.st.jobs[jid].update(status="succeeded")).start()
        c = self.client(sleep=lambda s: time.sleep(0.05))
        r = c.follow(jid, timeout=10)
        self.assertEqual(r.job.status, "succeeded")
        self.assertEqual(self.cancels(), [])

    def test_a_wait_ends_by_its_deadline_even_when_reads_hang(self):
        jid = self.job()

        def hang(h, b):
            time.sleep(3)
            return 503, {"error": {"code": "x", "message": "x"}}, {}
        self.st.hooks[("GET", f"/v1/jobs/{jid}")] = hang
        c = self.client(timeout=2.0, max_retries=3)
        t0 = time.monotonic()
        with self.assertRaises(WaitTimeout):
            c.wait(jid, timeout=0.5)
        self.assertLess(time.monotonic() - t0, 1.5)


class SetupJobs(Coordinator):
    PKGS = ["numpy"]

    def test_a_garbled_answer_to_a_stored_gpu_submit_keeps_its_setup_job(self):
        def gpu_post(h, body):
            if h.path.split("?")[0] == "/v1/jobs" and str(body.get("class", "")).startswith("gpu"):
                self.st.submit(h.headers.get("Idempotency-Key"), body)  # stored
                return 200, b"<html>proxy error</html>", {}
            return None
        self.st.hooks[("POST", "/v1/jobs")] = gpu_post
        with self.assertRaises(PogoroError) as cm:
            self.client().run("python train.py", gpu=True, packages=self.PKGS, idempotency_key="g1")
        self.assertEqual(cm.exception.code, "invalid_response")
        (gpu,) = self.gpu_jobs()
        for a in gpu["body"]["after"]:
            self.assertEqual(self.st.jobs[a]["status"], "queued")  # never cancelled
        self.assertEqual(self.cancels(), [])

    def test_a_refusal_while_another_job_looks_the_setup_job_up_does_not_cancel_it(self):
        K1, K2 = "item-one", "item-two"

        def post_jobs(h, body):
            if h.path.split("?")[0] == "/v1/jobs" and h.headers.get("Idempotency-Key") == K1 and \
                    str(body.get("class", "")).startswith("gpu"):
                time.sleep(0.3)
                return 400, {"error": {"code": "invalid_field", "message": "env too large"}}, {}
            return None

        def get_job(h, body):
            jid = h.path.split("?")[0].rsplit("/", 1)[1]
            if jid in [j["id"] for j in self.setup_jobs()]:
                snap = dict(self.st.jobs[jid])
                snap.pop("body", None)
                time.sleep(1.0)  # the answer is made now, delivered late
                return 200, snap, {}
            return None
        self.st.hooks[("POST", "/v1/jobs")] = post_jobs
        self.st.hooks[("GET", "/v1/jobs/")] = get_job
        c = self.client()
        out = {}

        def go(k):
            try:
                out[k] = c.run("python train.py", gpu=True, packages=self.PKGS, idempotency_key=k)
            except Exception as e:  # noqa: BLE001
                out[k] = e
        t1 = threading.Thread(target=go, args=(K1,))
        t1.start()
        time.sleep(0.1)
        t2 = threading.Thread(target=go, args=(K2,))
        t2.start()
        t1.join()
        t2.join()
        self.assertIsInstance(out[K1], PogoroError)
        (gpu,) = self.gpu_jobs()
        for a in gpu["body"]["after"]:
            self.assertEqual(self.st.jobs[a]["status"], "queued")

    def test_a_key_limit_never_cancels_the_setup_job(self):
        limit = {"on": True}

        def post_limit(h, body):
            if h.path.split("?")[0] == "/v1/jobs" and limit["on"] and str(body.get("class", "")).startswith("gpu"):
                return 429, {"error": {"code": "key_limit_reached", "message": "daily", "limit": "daily_jobs"}}, {}
            return None
        self.st.hooks[("POST", "/v1/jobs")] = post_limit
        c = self.client()
        with self.assertRaises(KeyLimitExceeded):
            c.run("python train.py", gpu=True, packages=["scipy"], idempotency_key="msg-42")
        limit["on"] = False
        j = c.run("python train.py", gpu=True, packages=["scipy"], idempotency_key="msg-42")
        self.assertEqual(self.st.jobs[j.setup_job]["status"], "queued")
        j2 = self.client().run("python train.py", gpu=True, packages=["scipy"], idempotency_key="msg-42")
        self.assertEqual((j2.replayed, j2.id, j2.setup_job), (True, j.id, j.setup_job))
        self.assertEqual(self.cancels(), [])

    def test_a_key_is_never_left_on_a_cancelled_setup_job(self):
        refuse = {"on": True}

        def post(h, body):
            if h.path.split("?")[0] == "/v1/jobs" and refuse["on"] and str(body.get("class", "")).startswith("gpu"):
                return 400, {"error": {"code": "invalid_field", "message": "bad env"}}, {}
            return None
        self.st.hooks[("POST", "/v1/jobs")] = post
        c = self.client()
        with self.assertRaises(PogoroError):
            c.run("python train.py", gpu=True, packages=self.PKGS, idempotency_key="k7")
        (first,) = self.setup_jobs()
        self.assertEqual(first["status"], "cancelled")  # refused for good: ours, so cancelled
        refuse["on"] = False
        j = c.run("python train.py", gpu=True, packages=self.PKGS, idempotency_key="k7")
        self.assertNotEqual(j.setup_job, first["id"])
        self.assertEqual(self.st.jobs[j.setup_job]["status"], "queued")
        keys = [s["key"] for s in self.st.seen if s["m"] == "POST" and s["p"] == "/v1/jobs"]
        self.assertIn("k7:setup:2", keys)
        self.assertEqual(setup_idempotency_key("k" * 128, 2)[-8:], ":setup:2")
        self.assertLessEqual(len(setup_idempotency_key("k" * 128, 12)), 128)

    def test_a_setup_job_whose_first_answer_was_lost_is_still_ours(self):
        dropped = {"n": 0}

        def post(h, body):
            if h.path.split("?")[0] != "/v1/jobs":
                return None
            if not str(body.get("class", "")).startswith("gpu") and dropped["n"] == 0:
                dropped["n"] += 1
                self.st.submit(h.headers.get("Idempotency-Key"), body)  # stored, but the answer is lost
                h.close_connection = True
                h.connection.close()
                return "handled"
            if str(body.get("class", "")).startswith("gpu"):
                return 400, {"error": {"code": "invalid_field", "message": "bad env"}}, {}
            return None
        self.st.hooks[("POST", "/v1/jobs")] = post
        with self.assertRaises(PogoroError):
            self.client(max_retries=2, sleep=lambda s: None).run(
                "python train.py", gpu=True, packages=self.PKGS, idempotency_key="lost-1")
        (setup,) = self.setup_jobs()
        self.assertEqual(setup["status"], "cancelled")

    def lost_then(self, then, n):
        """GPU submits: the first is stored but its answer is lost, the next `n` get `then`."""
        tries = {"n": 0}

        def post(h, body):
            if h.path.split("?")[0] != "/v1/jobs" or not str(body.get("class", "")).startswith("gpu"):
                return None
            tries["n"] += 1
            if tries["n"] == 1:
                self.st.submit(h.headers.get("Idempotency-Key"), body)
                h.close_connection = True
                h.connection.close()
                return "handled"
            return then
        self.st.hooks[("POST", "/v1/jobs")] = post
        return tries

    def test_a_refusal_after_a_lost_answer_keeps_the_setup_job(self):
        for then, n in (((429, {"error": {"code": "rate_limited", "message": "slow down"}}, {}), 3),
                        ((400, {"error": {"code": "invalid_field", "message": "proxy says no"}}, {}), 1)):
            with self.subTest(status=then[0]):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.seen.clear()
                tries = self.lost_then(then, n)
                with self.assertRaises(PogoroError):
                    self.client(max_retries=3, sleep=lambda s: None).run(
                        "python train.py", gpu=True, packages=self.PKGS, idempotency_key="amb-%d" % then[0])
                self.assertEqual(tries["n"], 1 + n)
                self.assertEqual(len(self.gpu_jobs()), 1)  # the first try was stored
                self.assertEqual(self.cancels(), [])
                self.assertTrue(all(j["status"] == "queued" for j in self.setup_jobs()))

    def test_a_lost_answer_keeps_the_setup_job_for_a_later_refusal_too(self):
        tries = self.lost_then((400, {"error": {"code": "invalid_field", "message": "no"}}, {}), 1)
        c = self.client(max_retries=0)
        for _ in range(2):  # the caller tries again; the second try is refused for good
            with self.assertRaises(PogoroError):
                c.run("python train.py", gpu=True, packages=self.PKGS, idempotency_key="again-1")
        self.assertEqual(tries["n"], 2)
        self.assertEqual(self.cancels(), [])

    def test_a_reused_key_cancels_only_a_setup_job_surely_ours(self):
        made = {"n": 0}

        def post(h, body):
            if h.path.split("?")[0] != "/v1/jobs":
                return None
            key = h.headers.get("Idempotency-Key")
            if key.endswith(":setup") and made["n"] == 0:
                made["n"] += 1
                self.st.submit(key, body)  # made (by another process, say), then a 503
                return 503, {"error": {"code": "unavailable", "message": "x"}}, {}
            if str(body.get("class", "")).startswith("gpu"):
                return 422, {"error": {"code": "idempotency_key_reused", "message": "reused"}}, {}
            return None
        self.st.hooks[("POST", "/v1/jobs")] = post
        with self.assertRaises(IdempotencyKeyReused):
            self.client(max_retries=2, sleep=lambda s: None, gpu_enabled=True).run(
                "python train.py", gpu=True, packages=self.PKGS, idempotency_key="shared-1")
        self.assertEqual(self.cancels(), [])

    def test_a_fallen_back_key_is_redelivered_without_setup_jobs(self):
        self.st.gpu_refuse = True
        with mock.patch.object(C.Client, "_artifacts_ready", return_value=True):
            cmd = "python -c 'import torch; torch.zeros(1).cuda()'"  # wants a GPU, may fall back
            first = self.client(gpu_enabled=True).run(cmd, packages=self.PKGS, idempotency_key="fb-1")
            again = self.client(gpu_enabled=True).run(cmd, packages=self.PKGS, idempotency_key="fb-1")
        self.assertTrue(first.fallback)
        self.assertEqual((again.replayed, again.id), (True, first.id))
        keys = [x["key"] for x in self.st.seen if x["m"] == "POST" and x["p"] == "/v1/jobs"]
        self.assertFalse([k for k in keys if ":setup" in k], keys)
        self.assertEqual(self.setup_jobs(), [])

    def test_a_redelivery_after_the_setup_job_succeeded_gets_its_job_back(self):
        first = self.client().run("python train.py", gpu=True, packages=["pandas"], idempotency_key="queue-msg-7")
        self.st.jobs[first.setup_job]["status"] = "succeeded"
        names = sorted({o["artifact"] for o in self.st.jobs[first.setup_job]["body"]["outputs"]})
        self.st.artifacts = [{"id": "art%d" % i, "name": n, "version": "v1", "project_id": "p1", "digest": "sha256:x"}
                             for i, n in enumerate(names)]
        self.st.hooks[("GET", "/v1/artifacts/art")] = lambda h, b: (200, {"url": self.base + "/store/blob"}, {})
        self.st.hooks[("GET", "/store/")] = lambda h, b: (206, b"x", {"Content-Range": "bytes 0-0/1"})
        again = self.client().run("python train.py", gpu=True, packages=["pandas"], idempotency_key="queue-msg-7")
        self.assertEqual((again.replayed, again.id, again.setup_job), (True, first.id, first.setup_job))
        self.assertEqual(len(self.st.jobs), 2)

    def test_a_reused_key_with_no_earlier_setup_job_still_raises(self):
        self.st.artifacts = []
        self.st.submit("taken", {"image": "other", "command": ["x"]})
        with mock.patch.object(C.Client, "_artifacts_ready", return_value=True):
            with self.assertRaises(IdempotencyKeyReused):
                self.client().run("python train.py", gpu=True, packages=self.PKGS, idempotency_key="taken")
        # The setup job made while looking was cancelled again.
        self.assertTrue(all(j["status"] == "cancelled" for j in self.setup_jobs()))


class Cancels(Coordinator):
    def test_an_interrupted_durable_delivery_cancels_before_the_store_copy_ends(self):
        t = relay.Transfer(relay.TRANSPORT_RELAY, relay.INPUTS_DURABLE, [], "p")
        t.relay = True
        t._copy = threading.Thread(target=time.sleep, args=(2.0,), daemon=True)
        t._copy.start()
        when = []
        client = mock.Mock()
        client._cancel_quietly.side_effect = lambda jid: when.append(time.monotonic())
        t0 = time.monotonic()
        with mock.patch.object(relay._Sender, "send", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                t.deliver(client, Job(id="j1", status="queued", image="x"))
        self.assertLess(when[0] - t0, 0.5)
        self.assertTrue(t._stopper().is_set())

    def test_cancelling_async_invoke_during_the_submit_cancels_the_job(self):
        def slow(h, body):
            if h.path.split("?")[0] == "/v1/jobs":
                time.sleep(0.5)
            return None
        self.st.hooks[("POST", "/v1/jobs")] = slow

        async def main():
            ac = AsyncClient(self.base, TOK)
            t = asyncio.ensure_future(ac.invoke("echo hi"))
            await asyncio.sleep(0.2)
            t.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t
        asyncio.run(main())
        (job,) = self.st.jobs.values()
        self.assertEqual(job["status"], "cancelled")


class Limits(Coordinator):
    def test_bad_retry_settings_are_refused(self):
        for kw in ({"retry_max": -1}, {"retry_base": float("nan")}, {"max_retries": -1}, {"retry_max": float("inf")}):
            with self.assertRaises(ValueError, msg=kw):
                Client(self.base, TOK, **kw)

    def test_absurd_timeouts_are_clamped(self):
        c = Client(self.base, TOK, timeout=float("inf"), transfer_timeout=1e308)
        self.assertEqual((c.timeout, c.transfer_timeout), (C.MAX_TIMEOUT, C.MAX_TIMEOUT))
        _, job, _ = self.st.submit("t1", {"image": "x", "command": ["y"]})
        job["status"] = "succeeded"
        self.assertEqual(c.wait(job["id"], timeout=1e308).status, "succeeded")
        self.assertEqual(c.follow(job["id"], timeout=float("inf")).job.status, "succeeded")
        with self.assertRaises(ValueError):
            c.wait(job["id"], timeout=float("nan"))

    def test_reserved_key_suffixes_are_refused(self):
        c = self.client()
        for key in ("a:setup", "a:setup:2", "a:cpu", "a\n"):
            with self.assertRaises(ValueError, msg=key):
                c.run("echo", idempotency_key=key)
        for key in ("a:setupx", "setup", "a:cpus", "a:setup:x"):
            self.assertEqual(C.check_idempotency_key(key), key)
        self.assertEqual(self.st.jobs, {})

    def test_a_storage_error_body_is_not_copied_into_the_error(self):
        sig = "X-Amz-Signature=deadbeefcafe"
        for body, says in ((("https://store/x?" + sig + "&X-Amz-Credential=AKIAX").encode(), "storage answered HTTP 403"),
                           (b"<Error><Code>AccessDenied</Code><Message>" + sig.encode() + b"</Message></Error>",
                            "storage answered HTTP 403 (AccessDenied)")):
            url = raw_server(b"HTTP/1.1 403 Forbidden\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
                             % len(body) + body, self)
            self.st.hooks[("GET", "/v1/artifacts/a1/get")] = (lambda u: lambda h, b: (200, {"url": u + "/b?" + sig}, {}))(url)
            with self.assertRaises(PogoroError) as cm:
                self.client().download_artifact("a1")
            self.assertEqual(cm.exception.message, says)
            self.assertNotIn("deadbeef", str(cm.exception))
            self.assertNotIn("AKIA", str(cm.exception))

    def test_key_ids_are_quoted(self):
        c = self.client()
        for call in (lambda: c.update_key("a/b", name="x"), lambda: c.delete_key("../all")):
            with self.assertRaises(PogoroError):
                call()
        raw = [s["p"] for s in self.st.seen if "/keys/" in s["p"]]
        self.assertEqual(raw, ["/v1/keys/a%2Fb", "/v1/keys/..%2Fall"])

    def test_the_key_limit_wait_in_run_many_has_a_deadline(self):
        self.st.hooks[("POST", "/v1/jobs")] = lambda h, b: (
            429, {"error": {"code": "key_limit_reached", "message": "busy", "limit": "concurrent_jobs"}}, {})
        c = self.client(sleep=lambda s: time.sleep(0.01))
        t0 = time.monotonic()
        with self.assertRaises(KeyLimitExceeded):
            c.run_many(["echo a"], timeout=0.3)
        self.assertLess(time.monotonic() - t0, 5)

    def test_run_many_does_not_resend_a_job_whose_delivery_failed(self):
        calls = []

        def run(cmd, **kw):
            calls.append(kw["idempotency_key"])
            raise PogoroError(0, "connection", "relay dropped", {"job_id": "j1"})
        c = self.client(sleep=lambda s: None)
        with mock.patch.object(c, "run", run):
            with self.assertRaises(PogoroError):
                c.run_many(["echo a"], timeout=30)
        self.assertEqual(len(calls), 1)

    def test_a_repeated_key_reuses_its_transfer(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"data")
        self.addCleanup(os.unlink, f.name)
        c = self.client()
        up = {f.name: "/work/in/data"}
        a = c._transfer(up, "store", None, {"project_id": "p1"}, key="item-1")
        b = c._transfer(up, "store", None, {"project_id": "p1"}, key="item-1")
        other = c._transfer(up, "store", None, {"project_id": "p1"}, key="item-2")
        self.assertIs(a, b)
        self.assertIsNot(a, other)
        self.assertIsNot(a, c._transfer(up, "auto", None, {"project_id": "p1"}, key="item-1"))


class BoundedOutput(unittest.TestCase):
    def test_a_chunk_larger_than_the_limit_keeps_its_tail_on_a_character_boundary(self):
        t = _Tail(10)
        t.add("start ")
        t.add("é" * 20)  # 40 bytes, two per character
        self.assertEqual(t.text(), "é" * 5)
        self.assertTrue(t.truncated)
        t = _Tail(9)
        t.add("€" * 10)  # three bytes each: the cut lands mid-character
        self.assertEqual(t.text(), "€" * 3)

    def test_only_contiguous_text_is_kept(self):
        t = _Tail(8)
        for part in ("aaaa", "bbbb", "cccc"):
            t.add(part)
        self.assertEqual(t.text(), "bbbbcccc")
        t.add("x" * 20)
        self.assertEqual(t.text(), "x" * 8)


class RunManyStops(Coordinator):
    def test_one_items_404_stops_new_submits_without_cancelling_the_others(self):
        made = {}

        def post(h, body):
            if h.path.split("?")[0] != "/v1/jobs":
                return None
            code, job, hdrs = self.st.submit(h.headers.get("Idempotency-Key"), body)
            made[h.headers.get("Idempotency-Key")] = job["id"]
            job["status"] = "running"
            return code, job, hdrs

        def status(h, b):
            jid = h.path.split("?")[0].rsplit("/", 1)[1]
            if jid == made.get("bad"):
                return 404, {"error": {"code": "not_found", "message": "gone"}}, {}
            return None
        self.st.hooks[("POST", "/v1/jobs")] = post
        self.st.hooks[("GET", "/v1/jobs/")] = status
        threading.Timer(1.0, lambda: [j.update(status="succeeded") for j in self.st.jobs.values()
                                      if j["id"] != made.get("bad")]).start()
        c = self.client(sleep=lambda s: time.sleep(0.05))
        with self.assertRaises(PogoroError) as cm:
            c.run_many([{"command": "a", "idempotency_key": "bad"}, {"command": "b", "idempotency_key": "good"}],
                       parallel=2, timeout=20)
        self.assertEqual(cm.exception.status, 404)
        self.assertEqual(self.cancels(), [])
        self.assertEqual(self.st.jobs[made["good"]]["status"], "succeeded")


if __name__ == "__main__":
    unittest.main()
