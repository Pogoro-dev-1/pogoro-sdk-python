"""A fake coordinator that keeps idempotency keys like the real one (a replay for
the same key and the same raw request bytes, 422 idempotency_key_reused for
other bytes), with hooks to garble, delay or refuse any answer. 127.0.0.1 only.

`State(seq_ids=True)` names jobs j1, j2, ... so request bytes are repeatable."""
import hashlib
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class State:
    def __init__(self, seq_ids=False):
        self.lock = threading.Lock()
        self.seq_ids = seq_ids
        self.n = 0
        self.raws = []      # (key, raw bytes) of every job submit
        self.keys = {}      # idem key -> (body_json, job)
        self.jobs = {}      # id -> job dict
        self.seen = []      # requests
        self.hooks = {}     # (method, path-prefix) -> callable(handler, body) -> (code, obj, headers) or None
        self.gpu_refuse = False
        self.artifacts = []

    def submit(self, key, body, raw=None):
        """`raw`: the request's bytes, which the server hashes (a test that stores
        a job by hand without them gets json.dumps(body), as the SDK sends a
        main job)."""
        canon = raw if raw is not None else json.dumps(body).encode()
        with self.lock:  # one key at a time, as the real server does
            if key in self.keys:
                prev, job = self.keys[key]
                if prev != canon:
                    return 422, {"error": {"code": "idempotency_key_reused", "message": "reused"}}, {}
                return 201, job, {"Idempotent-Replayed": "true"}
            # As the real server does: a key with no record of its own replays
            # the job stored under its CPU fallback key (0.5.0 sent the CPU
            # fallback there), whatever the body.
            fk = cpu_fallback_key(key)
            if fk in self.keys:
                return 201, self.keys[fk][1], {"Idempotent-Replayed": "true"}
            if self.gpu_refuse and body.get("class", "").startswith("gpu"):
                return 400, {"error": {"code": "bad_request", "message": "no GPU hosts"}}, {}
            self.n += 1
            # As the real server does, a job sized by CPUs (no class) answers
            # with its CPUs (here 1 when the body names none).
            job = {"id": f"j{self.n}" if self.seq_ids else str(uuid.uuid4()), "status": "queued",
                   "image": body.get("image", ""), "class": body.get("class", ""),
                   "cpu": body.get("cpu") or (0 if body.get("class") else 1),
                   "command": body.get("command", []), "cost_micros": 0, "body": body}
            self.keys[key] = (canon, job)
            self.jobs[job["id"]] = job
        return 201, job, {}


def cpu_fallback_key(key):
    """The server's api.FallbackIdempotencyKey."""
    if len(key) + 4 <= 128:
        return key + ":cpu"
    return hashlib.sha256(key.encode()).hexdigest() + ":cpu"


def make_handler(st):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, code, obj, headers=None):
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
                body = raw
            path = self.path.split("?")[0]
            self.raw_body = raw
            st.seen.append({"m": self.command, "p": path, "key": self.headers.get("Idempotency-Key"),
                            "auth": self.headers.get("Authorization"), "body": body})
            for (m, pre), fn in list(st.hooks.items()):
                if m == self.command and path.startswith(pre):
                    out = fn(self, body)
                    if out == "handled":
                        return
                    if out is not None:
                        return self.send(*out)
            if self.command == "POST" and path == "/v1/jobs":
                st.raws.append((self.headers.get("Idempotency-Key"), raw))
                return self.send(*st.submit(self.headers.get("Idempotency-Key"), body, raw))
            if self.command == "GET" and path.startswith("/v1/jobs/") and path.count("/") == 3:
                j = st.jobs.get(path.rsplit("/", 1)[1])
                if j is None:
                    return self.send(404, {"error": {"code": "not_found", "message": "nope"}})
                return self.send(200, j)
            if self.command == "POST" and path.endswith("/cancel"):
                j = st.jobs.get(path.split("/")[3])
                if j:
                    j["status"] = "cancelled"
                return self.send(200, {})
            if path == "/v1/projects":
                return self.send(200, {"projects": [{"id": "p1", "name": "default"}]})
            if path == "/v1/artifacts" and self.command == "GET":
                return self.send(200, {"artifacts": st.artifacts})
            if path == "/v1/job-size":
                return self.send(200, {"gpu_classes": [{"class": "gpu.s", "price_micros_per_hour": 1}],
                                       "max_cpu": 16, "max_ram_mb": 65536})
            if "/logs" in path:
                return self.send(200, {"chunks": [], "next_seq": 0})
            return self.send(404, {"error": {"code": "not_found", "message": path}})

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _any
    return H


class _Quiet(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass  # a client that hung up early is expected in these tests


def serve(st=None):
    """(server, state, base URL). Call stop(server) when done."""
    st = st or State()
    srv = _Quiet(("127.0.0.1", 0), make_handler(st))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, st, f"http://127.0.0.1:{srv.server_address[1]}"


def stop(srv):
    srv.shutdown()
    srv.server_close()
