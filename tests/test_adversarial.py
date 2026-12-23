"""Regression tests from the adversarial review of 0.5.1: cut-off bodies,
garbled job answers, setup job bookkeeping, redelivery, relay and async
cancels, deadlines, bounded output and run_many's stop rules."""

import asyncio
import dataclasses
import hashlib
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

from pogoro import Client, PogoroError, WaitTimeout, gpu_setup, relay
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
    """The setup job design shared by the three SDKs: a setup job's key comes
    from its package set (pgr-setup:<sha256>), and the SDK never cancels one."""
    PKGS = ["numpy"]

    def run_gpu(self, key=None, client=None, cmd="python train.py", **kw):
        c = client or self.client(**kw)
        return c.run(cmd, gpu=True, packages=self.PKGS, idempotency_key=key)

    def setup_posts(self):
        return [x["key"] for x in self.st.seen if x["m"] == "POST" and x["p"] == "/v1/jobs"
                and str(x["key"] or "").startswith("pgr-setup:")]

    def assert_setups_untouched(self):
        ids = {j["id"] for j in self.setup_jobs()}
        self.assertTrue(ids)
        self.assertEqual([c for c in self.cancels() if c.split("/")[3] in ids], [])
        for j in self.setup_jobs():
            self.assertNotEqual(j["status"], "cancelled")

    def store_packages(self):
        """Every live setup job succeeded, and the packages are stored."""
        names = set()
        for j in self.setup_jobs():
            if j["status"] not in ("failed", "cancelled"):
                j["status"] = "succeeded"
            names |= {o["artifact"] for o in j["body"]["outputs"]}
        self.st.artifacts = [{"id": "art%d" % i, "name": n, "version": "v1", "project_id": "p1", "digest": "sha256:x"}
                             for i, n in enumerate(sorted(names))]
        self.st.hooks[("GET", "/v1/artifacts/art")] = lambda h, b: (200, {"url": self.base + "/store/blob"}, {})
        self.st.hooks[("GET", "/store/")] = lambda h, b: (206, b"x", {"Content-Range": "bytes 0-0/1"})

    def hook_gpu_post(self, fn):
        """fn(handler, body, n) for the n-th GPU submit (from 1); None passes it on."""
        n = {"n": 0}

        def post(h, body):
            if h.path.split("?")[0] == "/v1/jobs" and str(body.get("class", "")).startswith("gpu"):
                n["n"] += 1
                return fn(h, body, n["n"])
            return None
        self.st.hooks[("POST", "/v1/jobs")] = post
        return n

    def lose(self, h, body):
        self.st.submit(h.headers.get("Idempotency-Key"), body, h.raw_body)  # stored, but the answer is lost
        h.close_connection = True
        h.connection.close()
        return "handled"

    # -- keys ------------------------------------------------------------
    def test_the_setup_key_is_the_same_across_clients_items_and_keys(self):
        a = self.run_gpu("item-a")
        b = self.run_gpu("item-b")
        self.client().run_many([{"command": "python p.py %d" % i, "idempotency_key": "batch-%d" % i}
                                for i in range(3)], gpu=True, packages=self.PKGS, timeout=0.2, keep_going=True)
        keys = self.setup_posts()
        self.assertEqual(len(set(keys)), 1, keys)
        self.assertTrue(keys[0].startswith("pgr-setup:") and len(keys[0]) == 74)
        self.assertEqual(len(self.setup_jobs()), 1)
        self.assertEqual(a.setup_job, b.setup_job)
        (setup,) = self.setup_jobs()
        self.assertEqual(keys[0], setup_idempotency_key(setup["body"]))

    def test_a_key_of_128_characters(self):
        key = "k" * 128
        job = self.run_gpu(key)
        again = self.run_gpu(key)
        self.assertEqual((again.replayed, again.id), (True, job.id))
        gpu_keys = [x["key"] for x in self.st.seen if x["m"] == "POST" and x["key"] == key]
        self.assertEqual(len(gpu_keys), 2)

    def test_the_reserved_prefix_is_refused(self):
        for key in ("pgr-setup:abc", "pgr-setup:" + "0" * 64, "x:cpu"):
            with self.assertRaises(ValueError, msg=key):
                self.run_gpu(key)
        for key in ("x:setup", "x:setup:2", "pgr-setupx", "my-pgr-setup:1"):
            self.assertEqual(C.check_idempotency_key(key), key)
        self.assertEqual(self.st.jobs, {})

    # -- escalation --------------------------------------------------------
    def test_a_dead_setup_job_escalates_to_2_then_3_then_setup_failed(self):
        first = self.run_gpu("e1")
        (s1,) = self.setup_jobs()
        s1["status"] = "failed"
        second = self.run_gpu("e2")
        self.assertNotEqual(second.setup_job, first.setup_job)
        self.assertEqual(self.setup_posts()[-1], setup_idempotency_key(s1["body"], 2))
        self.st.jobs[second.setup_job]["status"] = "cancelled"
        third = self.run_gpu("e3")
        self.assertEqual(self.setup_posts()[-1], setup_idempotency_key(s1["body"], 3))
        self.st.jobs[third.setup_job]["status"] = "failed"
        with self.assertRaises(PogoroError) as cm:
            self.run_gpu("e4")
        self.assertEqual(cm.exception.code, "setup_failed")
        self.assertIn(third.setup_job, cm.exception.message)
        self.assertIn("Change the package set", cm.exception.message)
        self.assertIn("idempotency window", cm.exception.message)
        self.assertEqual(cm.exception.details["job_id"], third.setup_job)
        self.assertEqual(len(self.setup_jobs()), 3)
        self.assertEqual(self.cancels(), [])

    def test_a_setup_job_the_server_has_forgotten_escalates(self):
        self.run_gpu("f1")
        (s1,) = self.setup_jobs()
        del self.st.jobs[s1["id"]]  # its status reads 404
        job = self.run_gpu("f2")
        self.assertNotEqual(job.setup_job, s1["id"])
        self.assertEqual(self.setup_posts()[-1], setup_idempotency_key(s1["body"], 2))

    def test_an_unreadable_setup_status_is_raised_not_guessed(self):
        self.run_gpu("u1")
        (s1,) = self.setup_jobs()
        self.st.hooks[("GET", "/v1/jobs/" + s1["id"])] = lambda h, b: (
            503, {"error": {"code": "unavailable", "message": "x"}}, {})
        with self.assertRaises(PogoroError) as cm:
            self.run_gpu("u2", max_retries=1, sleep=lambda s: None)
        self.assertEqual(cm.exception.status, 503)
        self.assertEqual(len(self.setup_jobs()), 1)

    # -- concurrency -------------------------------------------------------
    def test_two_concurrent_first_calls_share_one_setup_job(self):
        def slow(h, body):
            if h.path.split("?")[0] == "/v1/jobs" and str(h.headers.get("Idempotency-Key")).startswith("pgr-setup:"):
                time.sleep(0.4)
            return None
        self.st.hooks[("POST", "/v1/jobs")] = slow
        for clients in ("one", "two"):
            with self.subTest(clients=clients):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.seen.clear()
                shared = self.client()
                out = []
                threads = [threading.Thread(target=lambda k=k: out.append(
                    self.run_gpu(k, client=shared if clients == "one" else None))) for k in ("c1", "c2")]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(len(self.setup_jobs()), 1)
                self.assertEqual(len({j.setup_job for j in out}), 1)
                self.assertEqual(len(self.setup_posts()), 1 if clients == "one" else 2)

    # -- never cancelled -----------------------------------------------------
    def test_no_path_cancels_a_setup_job(self):
        def refused(h, b, n):
            return 400, {"error": {"code": "invalid_field", "message": "bad env"}}, {}

        def lost_then_429(h, b, n):
            if n == 1:
                return self.lose(h, b)
            return 429, {"error": {"code": "rate_limited", "message": "slow"}}, {}

        def lost_then(status):
            def fn(h, b, n):
                return self.lose(h, b) if n == 1 else (status, {"error": {"code": "x", "message": "x"}}, {})
            return fn

        cases = {"refusal": refused, "lost then 429": lost_then_429, "lost then 409": lost_then(409),
                 "lost then 503": lost_then(503), "garbled": lambda h, b, n: (200, b"<html>", {})}
        for name, fn in cases.items():
            with self.subTest(name):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.seen.clear()
                self.hook_gpu_post(fn)
                with self.assertRaises(PogoroError):
                    self.run_gpu("n-" + name.replace(" ", "-"), max_retries=3, sleep=lambda s: None)
                self.assert_setups_untouched()
        self.st.hooks.clear()

        with self.subTest("abort"):
            real = C.Client._exchange

            def interrupt(c, method, path, body=None, *a, **kw):
                if method == "POST" and isinstance(body, dict) and str(body.get("class", "")).startswith("gpu"):
                    raise KeyboardInterrupt
                return real(c, method, path, body, *a, **kw)
            with mock.patch.object(C.Client, "_exchange", interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_gpu("n-abort")
            self.assert_setups_untouched()

        with self.subTest("timeout"):
            c = self.client(sleep=lambda s: time.sleep(0.02))
            with self.assertRaises(WaitTimeout):
                c.invoke("python train.py", gpu=True, packages=self.PKGS, timeout=0.2)
            self.assertEqual(len(self.cancels()), 1)  # the GPU job only
            self.assert_setups_untouched()

        with self.subTest("batch stop"):
            with self.assertRaises(WaitTimeout):
                self.client(sleep=lambda s: time.sleep(0.02)).run_many(
                    ["python a.py", "python b.py"], gpu=True, packages=self.PKGS, timeout=0.3)
            self.assert_setups_untouched()

        with self.subTest("cpu fallback"):
            self.st.gpu_refuse = True
            job = self.client(gpu_enabled=True).run("python -c 'import torch; torch.zeros(1).cuda()'",
                                                    packages=self.PKGS, idempotency_key="n-fb")
            self.st.gpu_refuse = False
            self.assertTrue(job.fallback)
            self.assert_setups_untouched()

    # -- redelivery ----------------------------------------------------------
    def test_a_redelivery_after_the_setup_job_succeeded_gets_its_job_back(self):
        # Also with a 429 or a 503 on the setup lookup (adapted from Node's ownreplay429b).
        for first in (None, 429, 503):
            with self.subTest(first=first):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.hooks.clear()
                self.st.artifacts = []
                job = self.run_gpu("queue-msg-7")
                self.store_packages()
                if first:
                    once = {"done": False}

                    def busy(h, body):
                        if str(h.headers.get("Idempotency-Key")).startswith("pgr-setup:") and not once["done"]:
                            once["done"] = True
                            return first, {"error": {"code": "busy", "message": "busy"}}, {}
                        return None
                    self.st.hooks[("POST", "/v1/jobs")] = busy
                again = self.run_gpu("queue-msg-7", max_retries=2, sleep=lambda s: None)  # a fresh client
                self.assertEqual((again.replayed, again.id, again.setup_job), (True, job.id, job.setup_job))
                self.assertEqual(len(self.st.jobs), 2)

    def test_items_that_shared_a_setup_job_are_each_redelivered(self):
        # Adapted from Node's shared_redeliver / shared_redeliver2.
        for state in ("queued", "succeeded"):
            with self.subTest(state=state):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.hooks.clear()
                self.st.artifacts = []
                c1 = self.client()
                first = [self.run_gpu("msg-%d" % i, client=c1, cmd="python part.py %d" % i) for i in range(3)]
                self.assertEqual(len({j.setup_job for j in first}), 1)
                if state == "succeeded":
                    self.store_packages()
                c2 = self.client()
                for i in (1, 0, 2):
                    again = self.run_gpu("msg-%d" % i, client=c2, cmd="python part.py %d" % i)
                    self.assertEqual((again.replayed, again.id), (True, first[i].id))
                self.assertEqual(len(self.st.jobs), 4)
                self.assertEqual(self.cancels(), [])

    def test_run_many_items_sharing_a_setup_job_never_cancel_it(self):
        # Node's sharedmix: one item ok, one refused, one stored with its answer lost, one stored then a 500.
        def mixed(h, body, n):
            what = body["command"][-1].rsplit(" ", 1)[-1]
            if what == "refuse":
                return 400, {"error": {"code": "invalid", "message": "no"}}, {}
            if what == "lost":
                return self.lose(h, body)
            if what == "fivexx":
                self.st.submit(h.headers.get("Idempotency-Key"), body, h.raw_body)
                return 500, {"error": {"code": "internal", "message": "oops"}}, {}
            return None
        self.hook_gpu_post(mixed)
        out = self.client(sleep=lambda s: time.sleep(0.02)).run_many(
            ["python part.py ok", "python part.py refuse", "python part.py lost", "python part.py fivexx"],
            gpu=True, packages=self.PKGS, timeout=0.3, keep_going=True, parallel=4)
        self.assertTrue(any(isinstance(x, PogoroError) and x.status == 400 for x in out))
        self.assertEqual(len(self.setup_jobs()), 1)
        (setup,) = self.setup_jobs()
        self.assertNotEqual(setup["status"], "cancelled")
        for j in self.gpu_jobs():
            self.assertEqual(j["body"]["after"], [setup["id"]])

    def test_a_reused_key_with_no_earlier_setup_job_still_raises(self):
        self.st.submit("taken", {"image": "other", "command": ["x"]})
        with mock.patch.object(C.Client, "_artifacts_ready", return_value=True):
            for _ in range(3):
                with self.assertRaises(IdempotencyKeyReused):
                    self.run_gpu("taken")
        # Looking for the earlier setup job made one (a POST is the only way to
        # look), and only one however often it is tried; it is not cancelled.
        self.assertEqual(len(self.setup_jobs()), 1)
        self.assertEqual(len(self.st.jobs), 2)
        self.assertEqual(self.cancels(), [])

    def test_a_passing_storage_error_is_not_read_as_not_stored(self):
        # adv-py3 s_setup I: a redelivery whose readiness check hits a 503.
        first = self.run_gpu("I2")
        self.store_packages()
        ready = self.run_gpu("I2b")  # packages stored: no setup job
        self.assertEqual(ready.setup_job, "")
        n = len(self.st.jobs)
        for route in ("/store/", "/v1/artifacts/art"):
            with self.subTest(route=route):
                saved = self.st.hooks[("GET", route)]
                self.st.hooks[("GET", route)] = lambda h, b: (503, {"error": {"code": "unavailable", "message": "x"}}, {})
                with self.assertRaises(PogoroError) as cm:
                    self.run_gpu("I2b", max_retries=2, sleep=lambda s: None)
                self.assertEqual(cm.exception.status, 503)
                self.assertEqual(len(self.st.jobs), n)  # nothing sent with a different body
                self.st.hooks[("GET", route)] = saved
        # A 503 that passes is ridden out.
        fails = {"n": 0}

        def once(h, b):
            fails["n"] += 1
            if fails["n"] == 1:
                return 503, {"error": {"code": "unavailable", "message": "x"}}, {}
            return 206, b"x", {"Content-Range": "bytes 0-0/1"}
        self.st.hooks[("GET", "/store/")] = once
        again = self.run_gpu("I2b", max_retries=2, sleep=lambda s: None)
        self.assertEqual((again.replayed, again.id), (True, ready.id))
        # A 404 or 403 for the file, or a name missing from the listing, says it is not stored.
        names = [a["name"] for a in self.st.artifacts]
        self.st.hooks[("GET", "/store/")] = lambda h, b: (404, b"", {})
        self.assertFalse(self.client()._artifacts_ready("p1", names))
        self.st.hooks[("GET", "/store/")] = lambda h, b: (403, b"", {})  # says nothing about the file
        with self.assertRaises(PogoroError) as cm:
            self.client()._artifacts_ready("p1", names)
        self.assertEqual(cm.exception.status, 403)
        self.assertFalse(self.client()._artifacts_ready("p1", names + ["pgr-pkgs-missing"]))
        self.assertEqual(first.setup_job, self.setup_jobs()[0]["id"])

    def test_a_succeeded_setup_job_whose_packages_are_gone_is_dead(self):
        # adv-py3 s_setup J.
        first = self.run_gpu("J1")
        self.st.jobs[first.setup_job]["status"] = "succeeded"  # but nothing is stored
        job = self.run_gpu("J2")
        self.assertNotEqual(job.setup_job, first.setup_job)
        self.assertEqual(self.setup_posts()[-1], setup_idempotency_key(self.st.jobs[first.setup_job]["body"], 2))
        self.assertEqual(self.st.jobs[job.id]["body"]["after"], [job.setup_job])

    def test_the_resend_sends_the_exact_bytes_of_the_first_submit(self):
        # The server hashes raw bytes: the body that waited for the setup job is
        # rebuilt by add_packages, so its keys come in the same order, also when
        # the package set adds an env (adv-py3 s_setup R).
        orig = gpu_setup.package_set

        def with_env(*a, **kw):
            ps = orig(*a, **kw)
            return dataclasses.replace(ps, env=(("PGR_TEST_ENV", "1"),)) if ps is not None else ps
        for kw in ({}, {"env": {"A": "1"}}):
            with self.subTest(**kw):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.hooks.clear()
                self.st.raws.clear()
                self.st.artifacts = []
                with mock.patch.object(gpu_setup, "package_set", with_env):
                    first = self.run_gpu("R1", **{}) if not kw else self.client().run(
                        "python train.py", gpu=True, packages=self.PKGS, idempotency_key="R1", **kw)
                    self.assertIn("PGR_TEST_ENV", self.st.jobs[first.id]["body"]["env"])
                    self.store_packages()
                    again = self.client().run("python train.py", gpu=True, packages=self.PKGS,
                                              idempotency_key="R1", **kw)
                self.assertEqual((again.replayed, again.id), (True, first.id))
                raws = [raw for k, raw in self.st.raws if k == "R1"]
                self.assertEqual(raws[0], raws[-1])

    def test_a_changed_body_under_the_same_key_raises_and_leaves_the_setup_job(self):
        # Node's ownreplay429 B: the caller changed an option under the same key.
        job = self.run_gpu("K")
        with self.assertRaises(IdempotencyKeyReused):
            self.run_gpu("K", cmd="python train.py --lr 2")
        self.assertEqual(self.st.jobs[job.setup_job]["status"], "queued")
        self.assertEqual(self.cancels(), [])

    def test_a_redelivery_whose_setup_job_died_gets_its_job_back(self):
        # Node's deadreplay: K's job waits on a setup job that then failed. The
        # redelivery replays that job (it will not run: its setup job failed).
        for stored in (False, True):
            with self.subTest(stored=stored):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.hooks.clear()
                self.st.artifacts = []
                job = self.run_gpu("K")
                self.st.jobs[job.setup_job]["status"] = "failed"
                other = self.run_gpu("K2")  # escalates to :2
                self.assertNotEqual(other.setup_job, job.setup_job)
                if stored:
                    self.store_packages()
                again = self.run_gpu("K")
                self.assertEqual((again.replayed, again.id, again.setup_job), (True, job.id, job.setup_job))
                self.assertEqual(len(self.setup_jobs()), 2)
                self.assertEqual(self.cancels(), [])

    def test_an_error_on_the_setup_lookup_is_raised_not_read_as_none(self):
        # Node final review (a): the reused-key resend's POST of the setup key.
        self.st.submit("taken", {"image": "other", "command": ["x"]})
        answers = {
            "key_limit_reached": (429, {"error": {"code": "key_limit_reached", "message": "jobs at once"}}, {}),
            "rate_limited": (429, {"error": {"code": "rate_limited", "message": "slow down"}}, {}),
            "request_timeout": (408, {"error": {"code": "request_timeout", "message": "slow body"}}, {}),
        }
        for code, answer in answers.items():
            with self.subTest(code=code):
                tries = {"n": 0}

                def post(h, body, answer=answer):
                    if str(h.headers.get("Idempotency-Key") or "").startswith("pgr-setup:"):
                        tries["n"] += 1
                        return answer
                    return None
                self.st.hooks[("POST", "/v1/jobs")] = post
                with mock.patch.object(C.Client, "_artifacts_ready", return_value=True):
                    with self.assertRaises(PogoroError) as cm:
                        self.run_gpu("taken", max_retries=2, sleep=lambda s: None)
                self.assertNotIsInstance(cm.exception, IdempotencyKeyReused)
                self.assertEqual(cm.exception.code, code)
                # A passing 429 is retried first; a key limit or 408 is raised at once.
                self.assertEqual(tries["n"], 3 if code == "rate_limited" else 1)
        self.assertEqual(self.setup_jobs(), [])

    def test_a_redelivery_after_the_packages_were_gone_resends_without_the_setup_job(self):
        # Node final review (b): the first submit was built with the packages
        # stored; they are gone now, so this body waits for a setup job.
        with mock.patch.object(C.Client, "_artifacts_ready", return_value=True):
            first = self.run_gpu("M1")
        self.assertEqual(first.setup_job, "")
        again = self.run_gpu("M1")
        self.assertEqual((again.replayed, again.id, again.setup_job), (True, first.id, ""))
        self.assertNotIn("after", self.st.jobs[first.id]["body"])
        # Only the setup job of this try was made; the resend made nothing.
        self.assertEqual(len(self.st.jobs), 2)
        self.assertEqual(len(self.setup_jobs()), 1)
        # A key held by another job: the resend is refused too, and raised.
        self.st.submit("M2", {"image": "other", "command": ["x"]})
        with self.assertRaises(IdempotencyKeyReused):
            self.run_gpu("M2")
        self.assertEqual(len(self.st.jobs), 3)
        self.assertEqual(self.cancels(), [])

    def test_a_cpu_fallback_record_is_replayed_before_any_setup_lookup(self):
        # Node final review (c): a key that fell back, its GPU body answered reused.
        cmd = "python -c 'import torch; torch.zeros(1).cuda()'"
        self.st.gpu_refuse = True
        with mock.patch.object(C.Client, "_artifacts_ready", return_value=True):
            first = self.client(gpu_enabled=True).run(cmd, packages=self.PKGS, idempotency_key="K-C")
            self.assertTrue(first.fallback)
            self.st.gpu_refuse = False
            self.st.seen.clear()
            again = self.client(gpu_enabled=True).run(cmd, packages=self.PKGS, idempotency_key="K-C")
        self.assertEqual((again.replayed, again.id), (True, first.id))
        self.assertEqual(self.setup_posts(), [])  # no discovery POST, so no setup job
        self.assertEqual(self.setup_jobs(), [])
        # The packages are gone since: the GPU body (now waiting for a setup job)
        # is reused, and the CPU replay comes before the resend without it.
        self.st.seen.clear()
        again = self.client(gpu_enabled=True).run(cmd, packages=self.PKGS, idempotency_key="K-C")
        self.assertEqual((again.replayed, again.id), (True, first.id))
        posts = [x["body"].get("class", "cpu") for x in self.st.seen if x["m"] == "POST" and x["key"] == "K-C"]
        self.assertEqual(posts, ["gpu.s", "cpu"])
        # Preparing the GPU body sent the one setup job of these packages
        # (documented); the replay and resends sent none.
        self.assertEqual(len(self.setup_jobs()), 1)
        self.assertEqual(len(self.setup_posts()), 1)

    def test_waiters_on_a_failed_lookup_get_its_error(self):
        # Node final review (d): one lookup, not one per waiting call.
        calls, gate = {"n": 0}, threading.Event()

        def find(client, ps, project, body):
            calls["n"] += 1
            gate.wait(5)
            raise PogoroError(503, "unavailable", "setup lookup failed")
        c = self.client()
        errors = []

        def one():
            try:
                self.run_gpu(None, client=c)
            except PogoroError as e:
                errors.append(e.code)
        with mock.patch.object(C._Setups, "_find", staticmethod(find)):
            threads = [threading.Thread(target=one) for _ in range(6)]
            for t in threads:
                t.start()
            time.sleep(0.5)  # every call is waiting on the one lookup
            gate.set()
            for t in threads:
                t.join(10)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(errors, ["unavailable"] * 6)
        self.assertEqual(c._setups.inflight, {})

    def test_storage_answers_for_a_stored_file(self):
        # Node final review (e): S3 NoSuchKey (a 403 without list rights) is not
        # stored; 416 (an empty file) is stored.
        self.run_gpu("E1")
        self.store_packages()
        names = [a["name"] for a in self.st.artifacts]
        def s3(code):
            return b"<?xml version='1.0'?><Error><Code>" + code + b"</Code><Message>x</Message></Error>"
        for code, body, want in ((403, s3(b"NoSuchKey"), False), (404, s3(b"NoSuchKey"), False), (404, b"", False),
                                 (416, b"", True), (206, b"x", True)):
            with self.subTest(code=code, body=body[-50:]):
                self.st.hooks[("GET", "/store/")] = lambda h, b, code=code, body=body: (code, body, {})
                self.assertIs(self.client()._artifacts_ready("p1", names), want)
        # Any other 403 (an expired or skewed signature, a policy, a firewall)
        # says nothing about the file: raised, not read as "not stored".
        for body in (s3(b"AccessDenied"), s3(b"SignatureDoesNotMatch"), b"", b"<html>blocked</html>"):
            with self.subTest(body=body[-50:]):
                self.st.hooks[("GET", "/store/")] = lambda h, b, body=body: (403, body, {})
                with self.assertRaises(PogoroError) as cm:
                    self.client()._artifacts_ready("p1", names)
                self.assertEqual((cm.exception.status, cm.exception.code), (403, "storage"))
        # The API's download answer: 404 is not stored, 403 is raised.
        saved = self.st.hooks[("GET", "/v1/artifacts/art")]
        self.st.hooks[("GET", "/store/")] = lambda h, b: (206, b"x", {})
        for code, want in ((404, False), (403, None)):
            self.st.hooks[("GET", "/v1/artifacts/art")] = lambda h, b, code=code: (
                code, {"error": {"code": "x", "message": "x"}}, {})
            if want is None:
                with self.assertRaises(PogoroError):
                    self.client()._artifacts_ready("p1", names)
            else:
                self.assertIs(self.client()._artifacts_ready("p1", names), want)
        self.st.hooks[("GET", "/v1/artifacts/art")] = saved

    def test_a_050_cpu_fallback_key_is_replayed_by_the_server(self):
        # Node final review (f): 0.5.0 sent the CPU fallback under key:cpu (or the
        # SHA-256 of a long key + ":cpu"); the server answers the key itself,
        # which has no record, with that job, so nothing new starts.
        from tests._coordinator import cpu_fallback_key
        cmd = "python -c 'import torch; torch.zeros(1).cuda()'"
        for key in ("old-K", "o" * 126):
            with self.subTest(key=len(key)):
                _, cpu, _ = self.st.submit(cpu_fallback_key(key), {"image": "python:3.12-slim", "command": ["y"]})
                n = len(self.st.jobs)
                again = self.client(gpu_enabled=True).run(cmd, idempotency_key=key)
                self.assertEqual((again.replayed, again.id), (True, cpu["id"]))
                self.assertIn("ran on CPUs", again.fallback)
                self.assertEqual(len(self.st.jobs), n)

    # -- the resend is always the request that was refused, re-built ---------
    def test_a_reused_key_never_returns_the_job_of_another_request(self):
        # adv-py4 s_wrongjob W1-W4: one client, key K sent first for a.py with
        # packages, then for another job. The second must raise, not get a.py's job.
        def no_pk(c):
            return c.run("python b.py", gpu=True, idempotency_key="K")

        def prepared(c):
            img, argv, body = c.prepare("python b.py", gpu=True)
            body.update(image=img, command=argv)
            return c.submit(body, idempotency_key="K")

        def auto(c):
            return c.run("python -c 'import torch; torch.zeros(1).cuda()' b", gpu_enabled=True,
                         idempotency_key="K")

        def other_pk(c):
            return c.run("python b.py", gpu=True, packages=["scipy"], idempotency_key="K")
        for name, second, stored in (("W1", no_pk, False), ("W2", prepared, False), ("W3", auto, False),
                                     ("W4", no_pk, True), ("other packages", other_pk, False)):
            with self.subTest(name):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.hooks.clear()
                self.st.artifacts = []
                c = self.client(gpu_enabled=True) if second is auto else self.client()
                if stored:
                    self.run_gpu("warm", client=c)
                    self.store_packages()
                cmd = "python -c 'import torch; torch.zeros(1).cuda()' a" if second is auto else "python a.py"
                c.run(cmd, gpu=True if second is not auto else None, packages=self.PKGS, idempotency_key="K")
                setups = {j["id"] for j in self.setup_jobs()}
                n = len(self.st.jobs)
                with self.assertRaises(IdempotencyKeyReused):
                    second(c)
                # No job but a setup job its own preparation needs (other packages).
                self.assertEqual(len(self.st.jobs) - n, len({j["id"] for j in self.setup_jobs()} - setups))

    def test_packages_deleted_after_the_setup_job_succeeded(self):
        # adv-py4 s_deleted D1: K waited on :1, which succeeded; the packages
        # were deleted; a redelivery escalates to :2 and must still replay K.
        first = self.run_gpu("D1")
        self.store_packages()
        self.st.artifacts = []  # deleted
        for _ in range(2):
            again = self.run_gpu("D1")
            self.assertEqual((again.replayed, again.id, again.setup_job), (True, first.id, first.setup_job))
        self.assertEqual(len(self.setup_jobs()), 2)  # :1 and the :2 the redelivery prepared
        # At most 3 POSTs with the key per redelivery: body, then without, then :1.
        self.st.seen.clear()
        self.run_gpu("D1")
        self.assertEqual(len([x for x in self.st.seen if x["m"] == "POST" and x["key"] == "D1"]), 3)

    def test_a_key_that_waited_on_2_is_replayed_once_2_succeeded(self):
        # adv-py4 s_deleted D2: :1 succeeded and its packages were deleted, so K
        # waited on :2; :2 succeeded (the packages are stored again).
        self.run_gpu("warm")
        self.store_packages()
        self.st.artifacts = []
        first = self.run_gpu("D2")
        self.assertEqual(self.setup_posts()[-1], setup_idempotency_key(self.st.jobs[first.setup_job]["body"], 2))
        self.store_packages()
        again = self.run_gpu("D2")
        self.assertEqual((again.replayed, again.id, again.setup_job), (True, first.id, first.setup_job))
        self.assertEqual(len(self.setup_jobs()), 2)

    def test_a_misused_key_makes_at_most_one_setup_job_per_redelivery(self):
        # K holds another GPU job; the packages are stored (:1 succeeded).
        self.run_gpu("warm")
        self.store_packages()
        self.st.submit("taken", {"image": "other", "command": ["x"], "class": "gpu.s"})
        for _ in range(4):
            with self.assertRaises(IdempotencyKeyReused):
                self.run_gpu("taken")
        # :2 was made by the first lookup; while it is queued no later key is tried.
        self.assertEqual(len(self.setup_jobs()), 2)
        self.store_packages()  # :2 succeeded
        for _ in range(4):
            with self.assertRaises(IdempotencyKeyReused):
                self.run_gpu("taken")
        self.assertEqual(len(self.setup_jobs()), 3)  # :3, and never more than the three keys
        self.store_packages()
        for _ in range(2):
            with self.assertRaises(IdempotencyKeyReused):
                self.run_gpu("taken")
        self.assertEqual(len(self.setup_jobs()), 3)
        self.assertEqual(self.cancels(), [])

    def test_a_replayed_cpu_job_for_a_gpu_true_body_says_so(self):
        # A 0.5.0 key:cpu record, redelivered with gpu=True and packages.
        from tests._coordinator import cpu_fallback_key
        _, cpu, _ = self.st.submit(cpu_fallback_key("G"), {"image": "python:3.12-slim", "command": ["y"]})
        again = self.run_gpu("G")
        self.assertEqual((again.replayed, again.id), (True, cpu["id"]))
        self.assertIn("ran on CPUs", again.fallback)
        self.assertEqual(again.setup_job, "")  # a CPU job waits for no setup job

    def test_redeliveries_after_a_cpu_fallback_create_no_setup_job(self):
        # Node's exhaust A: a key whose GPU submit fell back, redelivered seven times.
        self.st.gpu_refuse = True
        cmd = "python -c 'import torch; torch.zeros(1).cuda()'"
        first = self.client(gpu_enabled=True).run(cmd, packages=self.PKGS, idempotency_key="K-A")
        for _ in range(7):
            again = self.client(gpu_enabled=True).run(cmd, packages=self.PKGS, idempotency_key="K-A")
            self.assertEqual((again.replayed, again.id), (True, first.id))
        self.assertEqual(len(self.setup_jobs()), 1)
        self.assertEqual(len(set(self.setup_posts())), 1)
        # With the packages stored, a redelivery sends no setup job at all.
        self.st.seen.clear()
        with mock.patch.object(C.Client, "_artifacts_ready", return_value=True):
            again = self.client(gpu_enabled=True).run(cmd, packages=self.PKGS, idempotency_key="K-A")
        self.assertEqual((again.replayed, again.id), (True, first.id))
        self.assertEqual(self.setup_posts(), [])
        self.assertEqual(self.cancels(), [])
        # Its setup job died: the redelivery prepares the GPU body first, so it
        # sends one :2 setup job (documented), then gets its CPU job back.
        (setup,) = self.setup_jobs()
        setup["status"] = "failed"
        again = self.client(gpu_enabled=True).run(cmd, packages=self.PKGS, idempotency_key="K-A")
        self.assertEqual((again.replayed, again.id), (True, first.id))
        self.assertEqual(len(self.setup_jobs()), 2)
        self.assertEqual(self.setup_posts()[-1], setup_idempotency_key(setup["body"], 2))

    def test_refusals_until_credit_is_added_never_run_out_of_setup_keys(self):
        # Node's exhaust B: the GPU job is refused (402) six times, then taken.
        self.hook_gpu_post(lambda h, b, n: (402, {"error": {"code": "insufficient_credit", "message": "top up"}}, {})
                           if n <= 6 else None)
        for _ in range(6):
            with self.assertRaises(PogoroError) as cm:
                self.run_gpu("K-B")
            self.assertEqual(cm.exception.status, 402)
        job = self.run_gpu("K-B")
        self.assertEqual(self.st.jobs[job.id]["body"]["after"], [job.setup_job])
        self.assertEqual(len(self.setup_jobs()), 1)
        self.assertEqual(self.cancels(), [])

    def test_an_empty_or_odd_2xx_answer_to_the_gpu_submit(self):
        # Node's empty2xx: the job may be stored; nothing is cancelled and a retry replays it.
        for raw in (b"", b"null", b'"ok"', b"[]", b"{}"):
            with self.subTest(raw=raw):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.seen.clear()

                def odd(h, body, n, raw=raw):
                    if n == 1:
                        self.st.submit(h.headers.get("Idempotency-Key"), body, h.raw_body)
                        return 201, raw, {}
                    return None
                self.hook_gpu_post(odd)
                with self.assertRaises(PogoroError) as cm:
                    self.run_gpu("odd")
                self.assertEqual(cm.exception.code, "invalid_response")
                self.assertEqual(self.cancels(), [])
                again = self.run_gpu("odd")
                self.assertTrue(again.replayed)
                self.assertEqual(len(self.gpu_jobs()), 1)

    # -- 0.5.2 -------------------------------------------------------------
    def replay_answer(self, answer):
        """Answer the first GPU submit with a replay of `answer`."""
        job = dict({"id": "jr", "status": "queued", "image": "x"}, **answer)
        self.hook_gpu_post(lambda h, b, n: (201, job, {"Idempotent-Replayed": "true"}) if n == 1 else None)

    def test_a_replayed_gpu_job_of_a_newer_class_is_not_a_cpu_fallback(self):
        # The server's GPU classes are rows and can grow; every one starts with "gpu.".
        for cls in ("gpu.xl", "gpu.h100"):
            with self.subTest(cls=cls):
                self.st.hooks.clear()
                self.replay_answer({"class": cls})
                job = self.run_gpu("new-" + cls)
                self.assertEqual((job.replayed, job.job_class, job.fallback), (True, cls, ""))
                self.assertTrue(job.setup_job)
                self.assertEqual(job.setup_job, self.setup_jobs()[0]["id"])

    def test_a_replay_without_a_class_is_a_cpu_job_only_when_it_has_cpus(self):
        # The same rule as the Rust SDK: an empty class with cpu > 0 is a CPU
        # job; with neither, the answer is left unlabelled.
        cases = (({"class": "", "cpu": 2}, True), ({"cpu": 1}, True), ({"class": "", "cpu": 0}, False),
                 ({}, False), ({"class": None}, False), ({"class": "cpu.l", "cpu": 4}, True))
        for i, (answer, cpu_job) in enumerate(cases):
            with self.subTest(answer=answer):
                self.st.hooks.clear()
                self.replay_answer(answer)
                job = self.run_gpu("cls-%d" % i)
                self.assertTrue(job.replayed)
                if cpu_job:
                    self.assertIn("ran on CPUs", job.fallback)
                    self.assertEqual(job.setup_job, "")
                else:
                    self.assertEqual(job.fallback, "")
                    self.assertTrue(job.setup_job)

    def test_a_submit_body_of_a_newer_gpu_class_is_labelled_when_a_cpu_job_comes_back(self):
        self.replay_answer({"class": "", "cpu": 2})
        job = self.client().submit({"image": "x", "command": ["y"], "class": "gpu.xl"}, idempotency_key="S")
        self.assertTrue(job.replayed)
        self.assertIn("ran on CPUs", job.fallback)

    def test_a_lost_or_preempted_setup_job_is_still_used(self):
        # The server requeues lost and preempted jobs: such a setup job will
        # still run, so the next call waits for it instead of sending :2.
        for status in ("lost", "preempted"):
            with self.subTest(status=status):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.seen.clear()
                first = self.run_gpu("L1-" + status)
                (s1,) = self.setup_jobs()
                s1["status"] = status
                second = self.run_gpu("L2-" + status)
                self.assertEqual(second.setup_job, first.setup_job)
                self.assertEqual(set(self.setup_posts()), {setup_idempotency_key(s1["body"])})
                self.assertEqual(len(self.setup_jobs()), 1)
                self.assertEqual(self.cancels(), [])

    def test_the_reused_key_lookup_stops_at_a_lost_or_preempted_setup_job(self):
        # As test_a_misused_key_makes_at_most_one_setup_job_per_redelivery, with
        # the :2 that the first lookup made then lost or preempted (requeued,
        # so nobody may go on to :3).
        for status in ("lost", "preempted"):
            with self.subTest(status=status):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.artifacts = []
                self.st.hooks.clear()
                self.run_gpu("warm")
                self.store_packages()
                self.st.submit("taken", {"image": "other", "command": ["x"], "class": "gpu.s"})
                with self.assertRaises(IdempotencyKeyReused):
                    self.run_gpu("taken")
                self.assertEqual(len(self.setup_jobs()), 2)
                (s2,) = [j for j in self.setup_jobs() if j["status"] == "queued"]
                s2["status"] = status
                for _ in range(3):
                    with self.assertRaises(IdempotencyKeyReused):
                        self.run_gpu("taken")
                self.assertEqual(len(self.setup_jobs()), 2)
                self.assertNotIn(setup_idempotency_key(s2["body"], 3), self.setup_posts())

    def test_a_redelivery_after_all_three_setup_keys_failed_raises_setup_failed(self):
        # README: preparing a redelivery whose setup job failed may first send
        # the next setup key; once :1-:3 have all failed it raises setup_failed.
        job = self.run_gpu("F")
        body = self.st.jobs[job.setup_job]["body"]
        for n in (2, 3):
            for s in self.setup_jobs():
                s["status"] = "failed"
            again = self.run_gpu("F")
            self.assertEqual((again.replayed, again.id, again.setup_job), (True, job.id, job.setup_job))
            self.assertEqual(self.setup_posts()[-1], setup_idempotency_key(body, n))
            self.assertEqual(len(self.setup_jobs()), n)
        for s in self.setup_jobs():
            s["status"] = "failed"
        self.st.seen.clear()
        with self.assertRaises(PogoroError) as cm:
            self.run_gpu("F")
        self.assertEqual(cm.exception.code, "setup_failed")
        self.assertEqual([x for x in self.st.seen if x["key"] == "F"], [])  # the job is not sent again
        self.assertEqual(len(self.setup_jobs()), 3)
        # The coordinator cancels the job (dependency_failed); wait shows it.
        self.st.jobs[job.id].update(status="cancelled", failure_reason="dependency_failed")
        done = self.client().wait(job.id, timeout=5, poll=0.01)
        self.assertEqual((done.status, done.failure_reason), ("cancelled", "dependency_failed"))
        self.assertEqual(self.cancels(), [])

    def test_a_key_with_only_a_050_cpu_fallback_answers_any_body_with_that_job(self):
        # README: the coordinator answers a key with no record of its own with
        # the job under key:cpu, whatever the body: another job gets it back.
        from tests._coordinator import cpu_fallback_key
        _, cpu, _ = self.st.submit(cpu_fallback_key("Z"), {"image": "python:3.12-slim", "command": ["y"]})
        n = len(self.st.jobs)
        c = self.client()
        other = c.run("python other.py", idempotency_key="Z")
        self.assertEqual((other.replayed, other.id, other.fallback), (True, cpu["id"], ""))
        sub = c.submit({"image": "python:3.12-slim", "command": ["z"]}, idempotency_key="Z")
        self.assertEqual((sub.replayed, sub.id, sub.fallback), (True, cpu["id"], ""))
        gpu = self.run_gpu("Z", cmd="python third.py")
        self.assertEqual((gpu.replayed, gpu.id), (True, cpu["id"]))
        self.assertIn("ran on CPUs", gpu.fallback)
        self.assertEqual(len(self.st.jobs) - n, len(self.setup_jobs()))  # only the GPU body's setup job


class Cancels(Coordinator):
    def running(self):
        _, job, _ = self.st.submit("r-%f" % time.monotonic(), {"image": "x", "command": ["y"]})
        job["status"] = "running"
        return job["id"]

    def test_a_failed_cancel_of_a_main_job_is_retried(self):
        # Node's cancelfail, for the main job: a 503 or a dropped connection on the cancel.
        for how in ("503", "network"):
            with self.subTest(how=how):
                jid = self.running()
                n = {"n": 0}

                def flaky(h, body, jid=jid, how=how):
                    if h.path != f"/v1/jobs/{jid}/cancel":
                        return None
                    n["n"] += 1
                    if n["n"] > 1:
                        return None
                    if how == "503":
                        return 503, {"error": {"code": "unavailable", "message": "x"}}, {}
                    h.close_connection = True
                    h.connection.close()
                    return "handled"
                self.st.hooks[("POST", f"/v1/jobs/{jid}/cancel")] = flaky
                c = self.client(max_retries=2, sleep=lambda s: None)
                with self.assertRaises(WaitTimeout):
                    c.follow(jid, timeout=0.1)
                self.assertEqual(n["n"], 2)
                self.assertEqual(self.st.jobs[jid]["status"], "cancelled")

    def test_follow_ends_by_its_deadline_when_logs_never_advance(self):
        # Node's logsloop: a /logs that ignores after_seq.
        jid = self.running()
        reads = {"n": 0}

        def stuck(h, b):
            reads["n"] += 1
            return 200, {"chunks": [{"seq": 1, "text": "x\n"}], "next_seq": 1}, {}
        self.st.hooks[("GET", f"/v1/jobs/{jid}/logs")] = stuck
        c = self.client(sleep=lambda s: time.sleep(0.05))
        self.assertEqual(len(list(c.logs(jid))), 1)  # one page, then it stops
        t0 = time.monotonic()
        with self.assertRaises(WaitTimeout):
            c.follow(jid, timeout=1)
        self.assertLess(time.monotonic() - t0, 4)

        jid = self.running()  # the timeout cancelled the first one
        self.st.hooks[("GET", f"/v1/jobs/{jid}/logs")] = stuck

        async def main():
            ac = AsyncClient(self.base, TOK)
            self.assertEqual(len([x async for x in ac.logs(jid)]), 1)
            with self.assertRaises(WaitTimeout):
                await ac.follow(jid, timeout=1)
        t0 = time.monotonic()
        asyncio.run(main())
        self.assertLess(time.monotonic() - t0, 6)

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

    def test_keys_with_a_trailing_newline_are_refused(self):
        with self.assertRaises(ValueError):
            self.client().run("echo", idempotency_key="a\n")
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


class BatchStops(Coordinator):
    def test_a_replay_submitted_after_another_items_error_is_not_cancelled(self):
        # Node's detach: an earlier delivery made item-1's job; item-0's 400 stops the batch
        # while item-1's submit (a replay of that job) is still on its way.
        for gpu in (False, True):
            with self.subTest(gpu=gpu):
                self.st.jobs.clear()
                self.st.keys.clear()
                self.st.hooks.clear()
                extra = {"gpu": True, "packages": ["numpy"]} if gpu else {}
                prev = self.client().run("python b.py", idempotency_key="item-1", **extra)
                self.st.jobs[prev.id]["status"] = "running"
                gate = threading.Event()

                def post(h, body):
                    key = h.headers.get("Idempotency-Key")
                    if h.path.split("?")[0] != "/v1/jobs":
                        return None
                    if key == "item-0":
                        return 400, {"error": {"code": "invalid", "message": "bad item 0"}}, {}
                    if key == "item-1":
                        gate.wait(5)
                    return None
                self.st.hooks[("POST", "/v1/jobs")] = post
                threading.Timer(0.2, gate.set).start()
                threading.Timer(0.6, lambda: self.st.jobs[prev.id].update(status="succeeded")).start()
                with self.assertRaises(PogoroError) as cm:
                    self.client(sleep=lambda s: time.sleep(0.05)).run_many(
                        [dict(command="python a.py", idempotency_key="item-0", **extra),
                         dict(command="python b.py", idempotency_key="item-1", **extra)], parallel=2, timeout=10)
                self.assertEqual(cm.exception.status, 400)
                self.assertEqual(self.st.jobs[prev.id]["status"], "succeeded")
                self.assertEqual(self.cancels(), [])

    def test_the_budget_still_cancels_after_another_items_error(self):
        # Node's stoporder (b): after a 400 stopped the batch, a sibling's cost passes the budget.
        polls = {"n": 0}

        def post(h, body):
            if h.path.split("?")[0] == "/v1/jobs" and "bad" in " ".join(body["command"]):
                time.sleep(0.05)
                return 400, {"error": {"code": "invalid", "message": "bad"}}, {}
            return None

        def get(h, b):
            j = self.st.jobs.get(h.path.split("?")[0].rsplit("/", 1)[1])
            if j and "cheap" in " ".join(j["command"]):
                polls["n"] += 1
                if polls["n"] > 3:
                    j.update(status="succeeded", cost_micros=5_000_000, running_cost_micros=5_000_000, exit_code=0)
            return None
        self.st.hooks[("POST", "/v1/jobs")] = post
        self.st.hooks[("GET", "/v1/jobs/")] = get
        t0 = time.monotonic()
        with self.assertRaises(PogoroError) as cm:
            self.client(sleep=lambda s: time.sleep(0.02)).run_many(
                ["echo bad", "echo cheap", "sleep 999"], parallel=3, max_cost_usd=1, timeout=10)
        self.assertLess(time.monotonic() - t0, 5)  # cancelled by the budget, not its own timeout
        self.assertEqual(cm.exception.status, 400)  # the first error is the one raised
        (slow,) = [j for j in self.st.jobs.values() if "999" in " ".join(j["command"])]
        self.assertEqual(slow["status"], "cancelled")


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
            code, job, hdrs = self.st.submit(h.headers.get("Idempotency-Key"), body, h.raw_body)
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
