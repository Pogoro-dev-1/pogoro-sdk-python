"""Idempotent job submits and split jobs (`parts=`), against a scripted fake coordinator."""

import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pogoro
from pogoro import Client, IdempotencyKeyReused, Job, KeyLimitExceeded, PogoroError
from pogoro.aio import AsyncClient
from pogoro.client import fallback_idempotency_key, mark_parts, split_fields
from pogoro import parts as P
from pogoro import remote as R

JOB = {"id": "j1", "status": "queued", "image": "img", "cpu": 1, "ram_mb": 2048}
JOB_SIZE = {"max_cpu": 16, "max_ram_mb": 65536, "ram_step_mb": 64, "max_parts": 8, "tick_seconds": 30,
            "cpu_price_per_hour_micros": 20000, "ram_price_per_gb_hour_micros": 5000,
            "gpu_classes": [{"name": "gpu.s", "price_per_tick_micros": 900}]}


class Fake(BaseHTTPRequestHandler):
    """Answers POST /v1/jobs from `script` (status, body, headers), one entry per
    request; "drop" closes the connection without an answer. With the script
    empty, a submit succeeds."""
    script = []
    seen = []

    def log_message(self, *a):
        pass

    def _send(self, code, obj, headers=None):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else None
        Fake.seen.append({"path": self.path, "key": self.headers.get("Idempotency-Key"), "body": body})
        if self.path != "/v1/jobs":
            return self._send(404, {"error": {"code": "not_found", "message": "no"}})
        step = Fake.script.pop(0) if Fake.script else (201, JOB, None)
        if step == "drop":
            self.close_connection = True
            self.connection.close()
            return
        self._send(*step)

    def do_GET(self):
        Fake.seen.append({"path": self.path, "key": self.headers.get("Idempotency-Key"), "body": None})
        if self.path == "/v1/job-size":
            return self._send(200, JOB_SIZE)
        if self.path.startswith("/v1/jobs/j1/logs"):
            return self._send(200, {"chunks": [], "next_seq": 0, "status": "running"})
        self._send(404, {"error": {"code": "not_found", "message": "no"}})


def err(status, code, message="x", **extra):
    return status, {"error": dict({"code": code, "message": message, "details": {}}, **extra)}, None


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Fake.script = []
        Fake.seen = []
        self.sleeps = []
        self.client = Client(self.url, "pgr_u_T", sleep=self.sleeps.append)

    def submits(self):
        return [s for s in Fake.seen if s["path"] == "/v1/jobs"]


class IdempotentSubmitTest(Base):
    def test_every_submit_gets_its_own_random_key(self):
        self.client.run("echo a")
        self.client.run("echo a")
        keys = [s["key"] for s in self.submits()]
        self.assertEqual(len(keys), 2)
        for k in keys:
            self.assertRegex(k, r"^[0-9a-f]{32}$")
        self.assertNotEqual(keys[0], keys[1])

    def test_dropped_connection_and_5xx_are_retried_with_the_same_key(self):
        Fake.script = ["drop", err(500, "internal"), err(502, "bad_gateway"),
                       (201, JOB, {"Idempotent-Replayed": "true"})]
        job = self.client.run("echo a")
        self.assertEqual(job.id, "j1")
        self.assertTrue(job.replayed)
        keys = {s["key"] for s in self.submits()}
        self.assertEqual(len(self.submits()), 4)
        self.assertEqual(len(keys), 1)

    def test_a_first_answer_is_not_marked_replayed(self):
        self.assertFalse(self.client.run("echo a").replayed)

    def test_caller_key_is_sent_as_is(self):
        self.client.run("echo a", idempotency_key="queue:msg-1.A_b")
        self.assertEqual(self.submits()[0]["key"], "queue:msg-1.A_b")
        self.assertNotIn("idempotency_key", self.submits()[0]["body"])

    def test_bad_caller_key_fails_before_sending(self):
        for bad in ("", "has space", "x" * 129, "slash/no", "é"):
            with self.assertRaises(ValueError):
                self.client.run("echo a", idempotency_key=bad)
        self.client.run("echo a", idempotency_key="x" * 128)
        self.assertEqual(len(self.submits()), 1)

    def test_key_reused_with_another_body_is_a_clear_error_and_not_retried(self):
        Fake.script = [err(422, "idempotency_key_reused", "this key was used for another job")]
        with self.assertRaises(IdempotencyKeyReused) as cm:
            self.client.run("echo b", idempotency_key="k1")
        self.assertEqual((cm.exception.status, cm.exception.code), (422, "idempotency_key_reused"))
        self.assertIsInstance(cm.exception, PogoroError)
        self.assertEqual(len(self.submits()), 1)

    def test_key_limit_and_quota_are_never_retried(self):
        for code in ("key_limit_reached", "quota_exceeded"):
            Fake.seen = []
            Fake.script = [err(429, code, limit="daily_jobs")]
            with self.assertRaises(PogoroError) as cm:
                self.client.run("echo a")
            self.assertEqual(cm.exception.code, code)
            self.assertEqual(len(self.submits()), 1)
        self.assertIsInstance(cm.exception, PogoroError)

    def test_key_limit_error_type(self):
        Fake.script = [err(429, "key_limit_reached", limit="daily_jobs")]
        with self.assertRaises(KeyLimitExceeded):
            self.client.run("echo a")

    def test_plain_429_is_retried_with_the_same_key(self):
        Fake.script = [(429, {"error": {"code": "rate_limited", "message": "slow"}}, {"Retry-After": "0"})]
        self.client.run("echo a")
        subs = self.submits()
        self.assertEqual(len(subs), 2)
        self.assertEqual(subs[0]["key"], subs[1]["key"])

    def test_refused_submit_is_not_retried(self):
        Fake.script = [err(400, "invalid")]
        with self.assertRaises(PogoroError):
            self.client.run("echo a")
        self.assertEqual(len(self.submits()), 1)

    def test_cpu_fallback_after_refused_gpu_submit_uses_the_same_key(self):
        # A refused submit stores nothing, so the CPU body goes under the same key.
        Fake.script = [err(422, "invalid", "no gpu hosts")]
        job = self.client.run("python train.py", gpu_enabled=True, idempotency_key="order-7")
        subs = self.submits()
        self.assertEqual([s["key"] for s in subs], ["order-7", "order-7"])
        self.assertIn("class", subs[0]["body"])
        self.assertNotIn("class", subs[1]["body"])
        self.assertTrue(job.fallback)

    def test_gpu_body_answered_reused_replays_the_earlier_cpu_job(self):
        # A retry of a call that fell back earlier: the key holds the CPU body.
        Fake.script = [err(422, "idempotency_key_reused", "other body"),
                       (200, JOB, {"Idempotent-Replayed": "true"})]
        job = self.client.run("python train.py", gpu_enabled=True, idempotency_key="order-8")
        subs = self.submits()
        self.assertEqual([s["key"] for s in subs], ["order-8", "order-8"])
        self.assertIn("class", subs[0]["body"])
        self.assertNotIn("class", subs[1]["body"])
        self.assertTrue(job.replayed)
        self.assertTrue(job.fallback)

    def test_both_bodies_reused_raise_the_first_error(self):
        Fake.script = [err(422, "idempotency_key_reused", "the gpu one"),
                       err(422, "idempotency_key_reused", "the cpu one")]
        with self.assertRaises(IdempotencyKeyReused) as cm:
            self.client.run("python train.py", gpu_enabled=True, idempotency_key="order-9")
        self.assertEqual(cm.exception.message, "the gpu one")
        self.assertEqual(len(self.submits()), 2)

    def test_fallback_key_stays_within_limits(self):
        self.assertEqual(fallback_idempotency_key("a"), "a:cpu")
        long = fallback_idempotency_key("k" * 128)
        self.assertLessEqual(len(long), 128)
        self.assertEqual(long, fallback_idempotency_key("k" * 128))
        self.assertNotEqual(long, "k" * 128)

    def test_submit_sends_a_prepared_body(self):
        image, argv, body = self.client.prepare("echo hi")
        body.update(image=image, command=argv)
        Fake.script = ["drop"]
        self.assertEqual(self.client.submit(body, idempotency_key="p-1").id, "j1")
        self.assertEqual([s["key"] for s in self.submits()], ["p-1", "p-1"])

    def test_run_many_gives_each_item_its_own_key(self):
        Fake.script = []
        orig = self.client.follow
        self.client.follow = lambda job_id, **kw: pogoro.Result(job=Job.from_api({**JOB, "status": "succeeded"}))
        try:
            self.client.run_many(["echo 1", {"command": "echo 2", "idempotency_key": "item-2"}], parallel=2)
            keys = sorted(s["key"] for s in self.submits())
            self.assertEqual(len(keys), 2)
            self.assertIn("item-2", keys)
            with self.assertRaises(ValueError):
                self.client.run_many(["echo 1", "echo 2"], idempotency_key="same")
        finally:
            self.client.follow = orig

    def test_run_many_keeps_the_key_when_waiting_out_a_key_limit(self):
        Fake.script = [err(429, "key_limit_reached", limit="concurrent_jobs")]
        self.client.follow = lambda job_id, **kw: pogoro.Result(job=Job.from_api({**JOB, "status": "succeeded"}))
        self.client.run_many(["echo 1"])
        subs = self.submits()
        self.assertEqual(len(subs), 2)
        self.assertEqual(subs[0]["key"], subs[1]["key"])

    def test_async_run_keeps_the_key_across_retries(self):
        Fake.script = ["drop"]

        async def go():
            ac = AsyncClient(self.url, "t", sleep=lambda s: None)
            return await ac.run("echo a", idempotency_key="async-1")
        self.assertEqual(asyncio.run(go()).id, "j1")
        self.assertEqual([s["key"] for s in self.submits()], ["async-1", "async-1"])

    def test_remote_functions_refuse_parts_and_keys(self):
        class C:
            gpu_enabled = False
        for opt in ({"parts": 2}, {"idempotency_key": "k"}):
            with self.assertRaises(ValueError):
                R._Call(C(), "proj", lambda: 1, (), {}, dict({"result": "json"}, **opt))


class SplitJobTest(Base):
    """Splitting is Pogoro's decision: the SDK marks a program that reads its
    part, and never sends a part size or count."""

    def test_a_program_that_reads_its_part_is_marked(self):
        self.client.run("python work.py", cpu=8, ram_mb=16384,
                        sources={"work.py": "import pogoro\ni, n = pogoro.part()  # PGR_PART_INDEX\n"})
        body = self.submits()[0]["body"]
        self.assertTrue(body["splittable"])
        self.assertNotIn("max_parts", body)
        self.assertNotIn("min_part_ram_mb", body)
        self.assertEqual((body["cpu"], body["ram_mb"]), (8, 16384))

    def test_the_command_alone_counts(self):
        self.client.run('sh -c "echo part $PGR_PART_INDEX of $PGR_PART_COUNT"', cpu=2, ram_mb=4096)
        self.assertTrue(self.submits()[0]["body"]["splittable"])

    def test_a_program_that_never_reads_its_part_is_not_marked(self):
        self.client.run("python work.py", cpu=8, ram_mb=16384, sources={"work.py": "print(1)\n"})
        self.assertNotIn("splittable", self.submits()[0]["body"])

    def test_parts_is_ignored_with_a_warning(self):
        with self.assertWarns(DeprecationWarning):
            self.client.run("python work.py", cpu=8, ram_mb=16384, parts=4, min_part_ram_mb=2048)
        body = self.submits()[0]["body"]
        for key in ("splittable", "max_parts", "min_part_ram_mb", "parts"):
            self.assertNotIn(key, body)
        with self.assertWarns(DeprecationWarning):
            self.client.run("python work.py", splittable=True)
        self.assertNotIn("splittable", self.submits()[1]["body"])

    def test_a_class_or_gpu_job_is_never_marked(self):
        self.client.run("echo $PGR_PART_INDEX", job_class="cpu.m")
        self.assertNotIn("splittable", self.submits()[0]["body"])
        self.client.run("echo $PGR_PART_INDEX", gpu=True)
        self.assertNotIn("splittable", self.submits()[1]["body"])

    def test_auto_size_marks_without_growing_the_job(self):
        self.client.run("python work.py", resources="auto", on_estimate=lambda plan: True,
                        sources={"work.py": "import os\nos.environ['PGR_PART_COUNT']\n"})
        body = self.submits()[0]["body"]
        self.assertTrue(body["splittable"])
        self.assertNotIn("max_parts", body)

    def test_mark_parts(self):
        self.assertEqual(mark_parts({"cpu": 1}, True), {"cpu": 1, "splittable": True})
        self.assertEqual(mark_parts({"cpu": 1}, False), {"cpu": 1})
        self.assertEqual(mark_parts({"class": "gpu.s"}, True), {"class": "gpu.s"})
        self.assertEqual(mark_parts({"cpu": 1, "interactive": True}, True), {"cpu": 1, "interactive": True})

    def test_split_fields_still_works_for_old_callers(self):
        self.assertEqual(split_fields(2), {"splittable": True, "max_parts": 2, "min_part_ram_mb": 1024})
        for bad in (1, 0, True, 2.5, "4"):
            with self.assertRaises(ValueError):
                split_fields(bad)

    def test_logs_of_one_part(self):
        list(self.client.logs("j1", part=1))
        self.assertIn("part=1", Fake.seen[-1]["path"])
        list(self.client.logs("j1"))
        self.assertNotIn("part=", Fake.seen[-1]["path"])

    def test_job_reads_its_parts(self):
        job = Job.from_api({**JOB, "splittable": True, "max_parts": 4, "min_part_ram_mb": 512,
                            "split_note": "runs as parts", "node_id": "secret",
                            "parts": [{"index": 0, "status": "running", "cpu": 1, "ram_mb": 1024, "exit_code": None,
                                       "node": "secret"},
                                      {"index": 1, "status": "succeeded", "cpu": 1, "ram_mb": 1024, "exit_code": 0}]})
        self.assertTrue(job.splittable)
        self.assertEqual([p.index for p in job.parts], [0, 1])
        self.assertEqual(job.parts[1].exit_code, 0)
        self.assertFalse(hasattr(job.parts[0], "node"))
        self.assertEqual(Job.from_api(JOB).parts, [])


class PartHelperTest(unittest.TestCase):
    def test_part_reads_the_environment(self):
        self.assertEqual(P.part({}), (0, 1))
        self.assertEqual(P.part({"PGR_PART_INDEX": "2", "PGR_PART_COUNT": "4"}), (2, 4))
        for bad in ({"PGR_PART_INDEX": "4", "PGR_PART_COUNT": "4"}, {"PGR_PART_INDEX": "x", "PGR_PART_COUNT": "2"},
                    {"PGR_PART_INDEX": "-1", "PGR_PART_COUNT": "2"}, {"PGR_PART_INDEX": "0", "PGR_PART_COUNT": "0"},
                    {"PGR_PART_INDEX": "1"}):
            self.assertEqual(P.part(bad), (0, 1))

    def test_shares_cover_every_item_once(self):
        for total in range(0, 23):
            for count in range(1, 9):
                got = []
                sizes = []
                for i in range(count):
                    s = P.my_share(range(total), index=i, count=count)
                    got += s
                    sizes.append(len(s))
                self.assertEqual(got, list(range(total)))
                self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_my_share_uses_the_environment(self):
        from unittest import mock
        with mock.patch.dict("os.environ", {"PGR_PART_INDEX": "1", "PGR_PART_COUNT": "3"}):
            self.assertEqual(pogoro.part(), (1, 3))
            self.assertEqual(pogoro.my_share(list("abcdefg")), ["d", "e"])
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(pogoro.my_share("abc"), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
