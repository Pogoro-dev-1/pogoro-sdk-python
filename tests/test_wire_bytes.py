"""The bytes of keyed job submits. The server hashes the raw request body for an
idempotency key, so a redelivery replays only identical bytes: main-job bodies
must stay byte for byte what 0.5.0 sent, and a setup job is sent as the exact
canonical JSON its key is hashed from (the same in the Node and Rust SDKs)."""

import hashlib
import json
import unittest

from pogoro import Client

from tests._coordinator import State, serve, stop

# sha256 of each main-job submit as 0.5.0 sent it, from the harness below run
# against the 0.5.0 sources (the same fake, job ids j1, j2, ...).
PINNED_050 = {
    "wire-cpu": "86c3f4b901bdd5cc215ba537e4b5cb8c55ec6ab8c90478651ad2e1428296b7d6",
    "wire-cpu-pk": "bfa188ad51e18ceef1e8fcd7f64a970307dbb839549295d062bc861cf3d10edc",
    "wire-cpu-opts": "66d0a2b751edefb7d556d84975adf43a0adc2c36f375fa77afe733addfd71881",
    "wire-gpu": "c83f32b3a1b9a17efae975e7903692b1f944b1f3d3a34319f3490df780b40b5f",
    "wire-gpu-pk": "c41b38fd00ce0243477bd79eea1d97c14da78c1c5d72b103c5f57064830716c7",
    "wire-auto": "c83f32b3a1b9a17efae975e7903692b1f944b1f3d3a34319f3490df780b40b5f",
    "wire-submit": "629419e48ec060ec855833ba1d9b1ba79e6cf4085ca970733aac1ca553ffb858",
}


def submit_bytes(client_class):
    """{key: sha256 of its raw request body} for each kind of keyed main-job
    submit, and the raw setup submits, against a fresh fake."""
    srv, st, base = serve(State(seq_ids=True))
    try:
        c = client_class(base, "pgr_TEST_WIRE", sleep=lambda s: None, max_retries=0)
        c.run("python a.py", idempotency_key="wire-cpu")
        c.run("python a.py", packages=["requests"], idempotency_key="wire-cpu-pk")
        c.run(["python", "a.py"], cpu=2, ram_mb=2048, env={"X": "1"}, timeout_s=60, idempotency_key="wire-cpu-opts")
        c.run("python a.py", gpu=True, idempotency_key="wire-gpu")
        c.run("python a.py", gpu=True, packages=["cupy"], idempotency_key="wire-gpu-pk")
        c.run("python a.py", gpu_enabled=True, idempotency_key="wire-auto")
        c.submit({"image": "python:3.12-slim", "command": ["echo", "hi"]}, idempotency_key="wire-submit")
    finally:
        stop(srv)
    main = {k: hashlib.sha256(raw).hexdigest() for k, raw in st.raws if k.startswith("wire-")}
    setups = [(k, raw) for k, raw in st.raws if not k.startswith("wire-")]
    return main, setups


class WireBytes(unittest.TestCase):
    def test_main_job_bytes_are_those_of_050(self):
        main, _ = submit_bytes(Client)
        self.assertEqual(main, PINNED_050)

    def test_a_setup_job_is_posted_as_the_bytes_its_key_hashes(self):
        _, setups = submit_bytes(Client)
        self.assertEqual(len(setups), 1)
        (key, raw), = setups
        body = json.loads(raw)
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        self.assertEqual(raw, canon)
        self.assertEqual(key, "pgr-setup:" + hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    unittest.main()
