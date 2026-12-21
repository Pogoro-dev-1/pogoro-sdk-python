import dataclasses
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pogoro
from pogoro import Client, Job, PogoroError, WaitTimeout

# Includes node fields on purpose: the SDK must drop them.
JOB = {"id": "j1", "status": "queued", "image": "img", "class": "cpu-small", "node_id": "n-secret", "node_name": "x"}


class Fixture(BaseHTTPRequestHandler):
    state = {"gets": 0, "seen": []}

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.state["seen"].append((self.path, self.headers["Authorization"], body))
        if self.path == "/v1/jobs":
            if not body.get("image") or body.get("command") == ["bad"]:
                return self._send(400, {"error": {"code": "invalid", "message": "image required"}})
            return self._send(201, JOB)
        if self.path == "/v1/schedules":
            return self._send(201, {"id": "s1", "name": body["name"], "cron": body["cron"], "job": body["job"],
                                    "enabled": body["enabled"]})
        self._send(404, {"error": {"code": "not_found", "message": "no"}})

    def do_PATCH(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.state["seen"].append((self.path, self.headers["Authorization"], body))
        if self.path == "/v1/schedules/s1":
            return self._send(200, {"id": "s1", **body})
        self._send(404, {"error": {"code": "not_found", "message": "no"}})

    def do_DELETE(self):
        self.state["seen"].append((self.path, self.headers["Authorization"], None))
        if self.path == "/v1/schedules/s1":
            self.send_response(204)
            self.end_headers()
            return
        self._send(404, {"error": {"code": "not_found", "message": "no"}})

    def do_GET(self):
        if self.path == "/v1/schedules":
            return self._send(200, {"schedules": [{"id": "s1"}]})
        if self.path == "/v1/jobs/j1":
            self.state["gets"] += 1
            status = "succeeded" if self.state["gets"] >= 3 else "running"
            return self._send(200, {**JOB, "status": status, "exit_code": 0 if status == "succeeded" else None})
        if self.path.startswith("/v1/jobs/j1/logs"):
            after = int(self.path.split("after_seq=")[1].split("&")[0])
            chunks = [c for c in ({"seq": 1, "text": "a"}, {"seq": 2, "text": "b"}) if c["seq"] > after]
            return self._send(200, {"chunks": chunks, "next_seq": chunks[-1]["seq"] if chunks else after, "status": "running"})
        if self.path == "/v1/host/stats":
            return self._send(200, {"currency": "USD", "totals": {"nodes": 1, "jobs": 4}, "nodes": [{"name": "node-1"}]})
        self._send(404, {"error": {"code": "not_found", "message": "no"}})


class ClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.client = Client(f"http://127.0.0.1:{cls.srv.server_port}", "pgr_u_TEST")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Fixture.state["gets"] = 0
        Fixture.state["seen"].clear()

    def test_run_sends_bearer_and_maps_class(self):
        job = self.client.run("img", ["echo", "hi"], job_class="cpu-small")
        self.assertEqual(job.id, "j1")
        path, auth, body = Fixture.state["seen"][0]
        self.assertEqual(auth, "Bearer pgr_u_TEST")
        self.assertEqual(body["class"], "cpu-small")
        self.assertNotIn("job_class", body)

    def test_run_sends_after_ids(self):
        dep = Job.from_api({**JOB, "id": "j0"})
        self.client.run("img", ["true"], after=[dep, "j2"])
        _, _, body = Fixture.state["seen"][0]
        self.assertEqual(body["after"], ["j0", "j2"])

    def test_waiting_is_not_terminal_and_after_parses(self):
        job = Job.from_api({**JOB, "status": "waiting", "after": ["j0"]})
        self.assertFalse(job.done)
        self.assertEqual(job.after, ["j0"])
        self.assertEqual(Job.from_api(JOB).after, [])

    def test_wait_polls_until_terminal(self):
        Fixture.state["gets"] = 0
        job = self.client.wait("j1", poll=0.01)
        self.assertEqual(job.status, "succeeded")
        self.assertEqual(job.exit_code, 0)

    def test_wait_timeout(self):
        with self.assertRaises(WaitTimeout):
            self.client.wait("j1", timeout=0.0, poll=0.01)

    def test_logs_paginate(self):
        self.assertEqual([c.text for c in self.client.logs("j1")], ["a", "b"])

    def test_host_stats(self):
        out = self.client.host_stats()
        self.assertEqual(out["totals"]["jobs"], 4)
        self.assertEqual(out["nodes"][0]["name"], "node-1")

    def test_error_envelope(self):
        with self.assertRaises(PogoroError) as cm:
            self.client.run(["bad"])
        self.assertEqual((cm.exception.status, cm.exception.code), (400, "invalid"))
        self.assertEqual(cm.exception.details, {})

    def test_local_mistakes_fail_before_sending(self):
        n = len(Fixture.state["seen"])
        for bad in ("", "   ", []):
            with self.assertRaises(ValueError):
                self.client.run(bad)
        with self.assertRaises(ValueError):
            self.client.run("", [])
        self.assertEqual(len(Fixture.state["seen"]), n)

    def test_run_string_uses_python_runtime_and_shell(self):
        self.client.run("echo hi")
        body = Fixture.state["seen"][-1][2]
        self.assertEqual(body["image"], "python:3.13-slim")
        self.assertEqual(body["command"], ["sh", "-c", "echo hi"])

    def test_legacy_image_command_form_still_works(self):
        self.client.run("alpine:3.22", ["echo", "x"], job_class="cpu.m")
        body = Fixture.state["seen"][-1][2]
        self.assertEqual((body["image"], body["command"], body["class"]), ("alpine:3.22", ["echo", "x"], "cpu.m"))

    def test_invoke_collects_output(self):
        Fixture.state["gets"] = 0
        r = self.client.invoke(["true"], timeout=5)
        self.assertTrue(r.ok)
        self.assertEqual(r.output, "ab")
        self.assertEqual(r.exit_code, 0)

    def test_token_not_in_repr(self):
        self.assertNotIn("pgr_u_TEST", repr(self.client))

    def test_schedules_crud(self):
        sc = self.client.create_schedule("nightly", "0 3 * * *", {"image": "img", "command": ["true"]})
        self.assertEqual((sc["id"], sc["enabled"]), ("s1", True))
        self.assertEqual(Fixture.state["seen"][0][0], "/v1/schedules")
        self.assertEqual([s["id"] for s in self.client.list_schedules()], ["s1"])
        up = self.client.update_schedule("s1", enabled=False)
        self.assertEqual(Fixture.state["seen"][-1][2], {"enabled": False})
        self.assertFalse(up["enabled"])
        self.assertIsNone(self.client.delete_schedule("s1"))
        with self.assertRaises(PogoroError) as cm:
            self.client.delete_schedule("missing")
        self.assertEqual(cm.exception.status, 404)

    def test_lost_and_preempted_are_terminal(self):
        self.assertTrue(Job.from_api({**JOB, "status": "lost"}).done)
        self.assertTrue(Job.from_api({**JOB, "status": "preempted"}).done)

    def test_models_carry_no_node_field(self):
        job = Job.from_api(JOB)
        names = {f.name for f in dataclasses.fields(Job)} | {f.name for f in dataclasses.fields(pogoro.LogPage)}
        for n in names:
            self.assertNotRegex(n, r"node|host|provider|ip_")
        self.assertFalse(hasattr(job, "node_id"))
        self.assertEqual(job.job_class, "cpu-small")


if __name__ == "__main__":
    unittest.main()
