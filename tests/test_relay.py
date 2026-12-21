"""Relayed transfer of job inputs: list, tickets, Noise, framing and fallback."""

import asyncio
import base64
import datetime
import hashlib
import io
import json
import os
import struct
import tempfile
import unittest
import uuid
from unittest import mock

from pogoro import PogoroError, relay
from pogoro.client import Client

HAVE_CRYPTO = relay.available()
if HAVE_CRYPTO:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.x509.oid import NameOID

NOW = 1_800_000_000.0


def rfc3339(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def a_relay(name="use1.relay.pogoro.net", **kw):
    r = {"name": name, "quic_port": 443, "tls_port": 443,
         "key_pin": base64.b64encode(hashlib.sha256(name.encode()).digest()).decode(), "region": "east"}
    r.update(kw)
    return r


def a_list(**kw):
    lst = {"serial": 7, "issued_at": rfc3339(NOW - 60), "expires_at": rfc3339(NOW + 3600),
           "relays": [a_relay(), a_relay("usw1.relay.pogoro.net", region="west")]}
    lst.update(kw)
    return lst


def pub_of(priv):
    return priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def sign_list(priv, lst, domain=relay.DOMAIN_RELAY_LIST, extra=None):
    payload = json.dumps(lst).encode() if not isinstance(lst, bytes) else lst
    doc = {"key_id": relay.key_id(pub_of(priv)), "payload": base64.b64encode(payload).decode(),
           "signature": base64.b64encode(priv.sign(domain + b"\x00" + payload)).decode()}
    doc.update(extra or {})
    return json.dumps(doc).encode()


class Names(unittest.TestCase):
    def test_accepts(self):
        for n in ("use1.relay.pogoro.net", "a.b", "r-1.x9", "x." + "a" * 63):
            relay.valid_name(n)

    def test_refuses(self):
        for n in ("", "localhost", "127.0.0.1", "[::1]", "::1", "10.0.0.1.", "Use1.relay.net", "a..b", "-a.b",
                  "a-.b", "a.b-", "a_b.c", "a.123", "a.0x1f", "a." + "b" * 64, "x" * 254, "a.b:443", "a.b/c"):
            with self.assertRaises(relay.RelayError, msg=n):
                relay.valid_name(n)

    def test_a_numeric_top_label_past_uint64_is_a_name_as_in_go(self):
        relay.valid_name("a." + "9" * 25)


@unittest.skipUnless(HAVE_CRYPTO, "cryptography is not installed")
class RelayListSignature(unittest.TestCase):
    def setUp(self):
        self.priv = Ed25519PrivateKey.generate()
        self.keys = [pub_of(self.priv)]

    def test_verifies(self):
        lst = relay.verify_relay_list(sign_list(self.priv, a_list()), self.keys, NOW)
        self.assertEqual(lst.serial, 7)
        self.assertEqual([r.name for r in lst.relays], ["use1.relay.pogoro.net", "usw1.relay.pogoro.net"])
        self.assertEqual(lst.relays[1].region, "west")
        self.assertEqual(lst.expires_at, float(int(NOW + 3600)))

    def test_go_time_forms(self):
        lst = a_list(issued_at="2027-01-15T08:00:00.123456789+02:00", expires_at="2027-01-16T06:00:00Z")
        got = relay.verify_relay_list(sign_list(self.priv, lst), self.keys,
                                      datetime.datetime(2027, 1, 15, 12, tzinfo=datetime.timezone.utc).timestamp())
        self.assertAlmostEqual(got.issued_at, datetime.datetime(2027, 1, 15, 6, 0, 0, 123457,
                                                                tzinfo=datetime.timezone.utc).timestamp(), places=3)

    def test_a_ticket_signature_is_not_a_list_signature(self):
        with self.assertRaisesRegex(relay.RelayError, "signature invalid"):
            relay.verify_relay_list(sign_list(self.priv, a_list(), domain=relay.DOMAIN_TICKET), self.keys, NOW)

    def test_other_key(self):
        other = Ed25519PrivateKey.generate()
        with self.assertRaisesRegex(relay.RelayError, "unknown key id"):
            relay.verify_relay_list(sign_list(other, a_list()), self.keys, NOW)
        # The right id with another key's signature.
        doc = json.loads(sign_list(other, a_list()))
        doc["key_id"] = relay.key_id(self.keys[0])
        with self.assertRaisesRegex(relay.RelayError, "signature invalid"):
            relay.verify_relay_list(json.dumps(doc).encode(), self.keys, NOW)

    def test_tampered_payload(self):
        doc = json.loads(sign_list(self.priv, a_list()))
        lst = a_list(relays=[a_relay("evil.example.com")])
        doc["payload"] = base64.b64encode(json.dumps(lst).encode()).decode()
        with self.assertRaisesRegex(relay.RelayError, "signature invalid"):
            relay.verify_relay_list(json.dumps(doc).encode(), self.keys, NOW)

    def test_validity(self):
        for now in (NOW + 3600, NOW + 7200, NOW - 60 - 301):
            with self.assertRaisesRegex(relay.RelayError, "expired or not yet valid"):
                relay.verify_relay_list(sign_list(self.priv, a_list()), self.keys, now)
        relay.verify_relay_list(sign_list(self.priv, a_list()), self.keys, NOW - 60 - 299)
        with self.assertRaisesRegex(relay.RelayError, "at most"):
            relay.verify_relay_list(sign_list(self.priv, a_list(expires_at=rfc3339(NOW + 31 * 86400))),
                                    self.keys, NOW)
        with self.assertRaisesRegex(relay.RelayError, "validity"):
            relay.verify_relay_list(sign_list(self.priv, a_list(expires_at=rfc3339(NOW - 60))), self.keys, NOW)

    def test_shape(self):
        bad = [
            a_list(serial=0),
            a_list(relays=[]),
            a_list(relays=[a_relay("10.1.2.3")]),
            a_list(relays=[a_relay(), a_relay()]),
            a_list(relays=[a_relay(tls_port=0)]),
            a_list(relays=[a_relay(quic_port=70000)]),
            a_list(relays=[a_relay(key_pin="abc")]),
            a_list(relays=[a_relay(region="mars")]),
            a_list(relays=[dict(a_relay(), address="203.0.113.5")]),
            dict(a_list(), extra=1),
            a_list(serial="7"),
            a_list(relays=[a_relay("r%d.relay.net" % i) for i in range(65)]),
        ]
        for lst in bad:
            with self.assertRaises(relay.RelayError, msg=json.dumps(lst)[:200]):
                relay.verify_relay_list(sign_list(self.priv, lst), self.keys, NOW)
        with self.assertRaisesRegex(relay.RelayError, "unknown field"):
            relay.verify_relay_list(sign_list(self.priv, a_list(), extra={"note": "x"}), self.keys, NOW)
        with self.assertRaisesRegex(relay.RelayError, "over"):
            relay.verify_relay_list(b" " * (relay.MAX_DOC_BYTES + 1), self.keys, NOW)

    def test_response_and_pinned_keys(self):
        doc = sign_list(self.priv, a_list())
        resp = {"signed": base64.b64encode(doc).decode(), "public_keys": [base64.b64encode(self.keys[0]).decode()],
                "input_timeout_s": 120}
        self.assertEqual(relay.verify_response(resp, [], NOW).serial, 7)
        other = pub_of(Ed25519PrivateKey.generate())
        with self.assertRaises(relay.RelayError):
            relay.verify_response(resp, [other], NOW)  # pinned keys replace the coordinator's
        with self.assertRaisesRegex(relay.RelayError, "no key"):
            relay.verify_response(dict(resp, public_keys=[]), [], NOW)

    def test_parse_public_keys(self):
        k = self.keys[0]
        got = relay.parse_public_keys(" %s , %s ," % (base64.b64encode(k).decode(),
                                                       base64.urlsafe_b64encode(k).decode().rstrip("=")))
        self.assertEqual(got, [k, k])
        with self.assertRaises(ValueError):
            relay.parse_public_keys("abcd")


class Guard(unittest.TestCase):
    def setUp(self):
        r = relay.Relay("use1.relay.pogoro.net", 443, 443, "x", "east")
        self.lst = relay.RelayList(1, NOW - 60, NOW + 60, (r,))

    def test_only_listed_names(self):
        self.assertEqual(self.lst.relay("use1.relay.pogoro.net", NOW).tls_port, 443)
        for name in ("127.0.0.1", "[::1]", "203.0.113.9", "use2.relay.pogoro.net", "USE1.relay.pogoro.net", ""):
            with self.assertRaises(relay.RelayError, msg=name):
                self.lst.relay(name, NOW)

    def test_expired_list_refuses_everything(self):
        with self.assertRaisesRegex(relay.RelayError, "expired"):
            self.lst.relay("use1.relay.pogoro.net", NOW + 60)


def make_ticket(job=None, attempt=1, role=relay.ROLE_CLIENT, crelay="use1.relay.pogoro.net",
                hrelay="usw1.relay.pogoro.net", ckey=b"\x01" * 32, hkey=b"\x02" * 32, max_bytes=1 << 20,
                issued=1_800_000_000, ttl=60):
    job = job or uuid.uuid4()
    b = b"PRT1" + b"k" * 8 + job.bytes + struct.pack(">H", attempt) + uuid.uuid4().bytes + uuid.uuid4().bytes
    b += bytes([role, len(crelay)]) + crelay.encode() + bytes([len(hrelay)]) + hrelay.encode()
    b += ckey + hkey + struct.pack(">qqq", max_bytes, issued, issued + ttl) + os.urandom(16)
    return b + b"s" * 64


class Tickets(unittest.TestCase):
    def test_parse(self):
        job = uuid.uuid4()
        t = relay.parse_ticket(make_ticket(job=job, attempt=2))
        self.assertEqual((t.job_id, t.attempt, t.role, t.relay), (job, 2, relay.ROLE_CLIENT, "use1.relay.pogoro.net"))
        self.assertEqual(relay.parse_ticket(make_ticket(role=relay.ROLE_HOST)).relay, "usw1.relay.pogoro.net")

    def test_string_form(self):
        raw = make_ticket()
        s = base64.urlsafe_b64encode(raw).decode().rstrip("=")
        self.assertEqual(relay.ticket_from_string(s), raw)
        for bad in (s + "=", s[:-1] + "+", s[:-1] + "/", "x" * 2000, s[:5]):
            with self.assertRaises(relay.RelayError):
                relay.ticket_from_string(bad)

    def test_malformed(self):
        for raw in (make_ticket(ttl=61), make_ticket(role=3), make_ticket(crelay="10.0.0.1"), make_ticket(attempt=0),
                    make_ticket(ckey=bytes(32)), make_ticket(max_bytes=0), make_ticket(max_bytes=(1 << 40) + 1),
                    make_ticket()[:-65], make_ticket() + b"x", b"PRT2" + make_ticket()[4:]):
            with self.assertRaises(relay.RelayError):
                relay.parse_ticket(raw)


@unittest.skipUnless(HAVE_CRYPTO, "cryptography is not installed")
class Pins(unittest.TestCase):
    def test_spki_is_the_raw_subject_public_key_info(self):
        for key in (ec.generate_private_key(ec.SECP256R1()), Ed25519PrivateKey.generate()):
            name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "use1.relay.pogoro.net")])
            now = datetime.datetime.now(datetime.timezone.utc)
            cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                    .serial_number(1).not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1))
                    .add_extension(x509.SubjectAlternativeName([x509.DNSName("use1.relay.pogoro.net")]), False)
                    .sign(key, None if isinstance(key, Ed25519PrivateKey) else hashes.SHA256()))
            der = cert.public_bytes(serialization.Encoding.DER)
            spki = key.public_key().public_bytes(serialization.Encoding.DER,
                                                 serialization.PublicFormat.SubjectPublicKeyInfo)
            self.assertEqual(relay.spki_of(der), spki)
            self.assertEqual(relay.key_pin(der), base64.b64encode(hashlib.sha256(spki).digest()).decode())
        with self.assertRaises(relay.RelayError):
            relay.spki_of(b"\x30\x05abc")


class Manifests(unittest.TestCase):
    def entry(self, path, data=b"x"):
        return {"artifact": "a", "path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def test_paths_relative_to_work(self):
        m = relay.manifest_of([self.entry("/work/in/a.csv"), self.entry("b")])
        self.assertEqual([f.path for f in m], ["in/a.csv", "b"])
        self.assertEqual(m[0].sha256, hashlib.sha256(b"x").digest())

    def test_refused(self):
        for entries in ([self.entry("a:b")], [self.entry("/work/a/../b")], [self.entry("/etc/passwd")],
                        [self.entry("A"), self.entry("a")], [self.entry("a"), self.entry("a/b")],
                        [self.entry("x\u0085y")], [self.entry("s/" + "n" * 256)],
                        [dict(self.entry("a"), sha256="zz")], [dict(self.entry("a"), size=-1)]):
            with self.assertRaises(relay.RelayError, msg=repr(entries)):
                relay.manifest_of(entries)

    def test_upload_name_as_pgr_run(self):
        self.assertEqual(relay.upload_name("/tmp/my data (1).csv", "ab" * 32), "upload-my-data-1-.csv-" + "ab" * 8)
        self.assertEqual(relay.upload_name("...", "cd" * 32), "upload-file-" + "cd" * 8)


class FakeConn:
    """The receiver's end of an xfer stream, in memory (duck-types relay.E2E)."""

    def __init__(self, sizes, offsets=None, mismatch=None, drop_after=None, bad_ack=False):
        self.sizes = sizes
        self.offsets = list(offsets or [0] * len(sizes))
        self.mismatch = mismatch
        self.drop_after = drop_after
        self.bad_ack = bad_ack
        self.inbox = asyncio.Queue()
        self.buf = b""
        self.written = bytearray()
        self.chunks = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.received = 0
        self.dropped = False
        self.inbox.put_nowait(struct.pack(">BI", relay.MSG_STATE, len(sizes))
                              + b"".join(struct.pack(">Q", o) for o in self.offsets))

    async def read_exactly(self, n):
        while len(self.buf) < n:
            item = await self.inbox.get()
            if item is None:
                raise ConnectionError("closed")
            self.buf += item
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    async def write(self, data):
        data = bytes(data)
        if self.dropped:
            raise ConnectionError("closed")
        if data[0] == relay.MSG_ERROR:
            self.written += data
            return
        typ, f, off, n = struct.unpack(">BIQI", data[:17])
        assert typ == relay.MSG_DATA and len(data) == 17 + n and off == self.offsets[f], (typ, f, off, n)
        self.chunks.append((f, off, n))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.received += n
        if self.drop_after is not None and self.received > self.drop_after:
            self.dropped = True
            self.inbox.put_nowait(None)
            return
        self.offsets[f] += n
        # Acknowledge on the next loop turn, so chunks can pile up in flight.
        asyncio.get_running_loop().call_soon(self._ack, f, self.offsets[f])

    def _ack(self, f, at):
        self.in_flight -= 1
        if at == self.sizes[f] and self.mismatch == f:
            self.inbox.put_nowait(bytes([relay.MSG_ERROR, relay.CODE_DIGEST_MISMATCH]))
            return
        off = at + (1 if self.bad_ack else 0)
        self.inbox.put_nowait(struct.pack(">BIQ", relay.MSG_ACK, f, off))
        if at == self.sizes[f] and all(o == s for o, s in zip(self.offsets, self.sizes)):
            self.inbox.put_nowait(bytes([relay.MSG_DONE]))


class Framing(unittest.TestCase):
    def setUp(self):
        # One loop per test, made current before FakeConn makes its Queue
        # (Python 3.9 binds a Queue to the current loop when it is made).
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.addCleanup(self.loop.close)
        self.addCleanup(asyncio.set_event_loop, None)
        self.files = [os.urandom(3 * relay.CHUNK_SIZE + 5), b"", os.urandom(1000)]
        self.manifest = [relay.File(f"f{i}", len(d), hashlib.sha256(d).digest()) for i, d in enumerate(self.files)]

    def opener(self, i, f):
        return io.BytesIO(self.files[i])

    def run_send(self, conn, window=relay.DEFAULT_WINDOW):
        self.loop.run_until_complete(relay.send_files(conn, self.manifest, self.opener, window=window))

    def test_chunks_offsets_and_window(self):
        conn = FakeConn([len(d) for d in self.files])
        self.run_send(conn, window=2)
        self.assertEqual(conn.chunks, [(0, 0, relay.CHUNK_SIZE), (0, relay.CHUNK_SIZE, relay.CHUNK_SIZE),
                                       (0, 2 * relay.CHUNK_SIZE, relay.CHUNK_SIZE), (0, 3 * relay.CHUNK_SIZE, 5),
                                       (2, 0, 1000)])
        self.assertEqual(conn.max_in_flight, 2)
        conn = FakeConn([len(d) for d in self.files])
        self.run_send(conn)
        self.assertLessEqual(conn.max_in_flight, relay.DEFAULT_WINDOW)

    def test_resumes_from_the_receivers_state(self):
        sizes = [len(d) for d in self.files]
        conn = FakeConn(sizes, offsets=[2 * relay.CHUNK_SIZE, 0, 1000])
        self.run_send(conn)
        self.assertEqual(conn.chunks, [(0, 2 * relay.CHUNK_SIZE, relay.CHUNK_SIZE), (0, 3 * relay.CHUNK_SIZE, 5)])

    def test_digest_mismatch(self):
        conn = FakeConn([len(d) for d in self.files], mismatch=2)
        with self.assertRaises(relay._RemoteError) as cm:
            self.run_send(conn)
        self.assertEqual(cm.exception.code, relay.CODE_DIGEST_MISMATCH)

    def test_bad_ack_and_bad_state(self):
        with self.assertRaises(relay._ProtocolError):
            self.run_send(FakeConn([len(d) for d in self.files], bad_ack=True))
        conn = FakeConn([len(d) for d in self.files], offsets=[0, 0, 1001])
        with self.assertRaises(relay._ProtocolError):
            self.run_send(conn)
        self.assertEqual(bytes(conn.written), bytes([relay.MSG_ERROR, relay.CODE_PROTOCOL]))

    def test_dropped_link(self):
        with self.assertRaises(ConnectionError):
            self.run_send(FakeConn([len(d) for d in self.files], drop_after=relay.CHUNK_SIZE))

    def test_a_file_that_shrank(self):
        self.files[2] = self.files[2][:10]
        conn = FakeConn([f.size for f in self.manifest])
        with self.assertRaisesRegex(relay.RelayError, "changed since the manifest"):
            self.run_send(conn)
        self.assertEqual(bytes(conn.written), bytes([relay.MSG_ERROR, relay.CODE_LOCAL]))


@unittest.skipUnless(HAVE_CRYPTO, "cryptography is not installed")
class Noise(unittest.TestCase):
    """The client handshake against a responder written from the Noise spec."""

    def responder(self, host_priv, host_pub, client_pub, job, attempt, tamper=False):
        async def serve(reader, writer):
            try:
                await respond(reader, writer)
            except Exception:  # noqa: BLE001 - the client sees the closed stream
                pass
            finally:
                writer.close()

        async def respond(reader, writer):
            s = relay._Stream(reader, writer)
            ss = relay._Symmetric(relay.NOISE_PROTOCOL)
            ss.mix_hash(relay.prologue(job, attempt))
            ss.mix_hash(client_pub)
            ss.mix_hash(host_pub)
            rec = await relay._read_record(s)
            assert rec[0] == relay.E2E_VERSION
            re_pub = rec[1:33]
            ss.mix_hash(re_pub)
            ss.mix_key(relay._dh(host_priv, re_pub))
            ss.mix_key(relay._dh(host_priv, client_pub))
            ss.decrypt_and_hash(rec[33:])
            e_priv, e_pub = relay.generate_key()
            ss.mix_hash(e_pub)
            ss.mix_key(relay._dh(e_priv, re_pub))
            ss.mix_key(relay._dh(e_priv, client_pub))
            msg = e_pub + ss.encrypt_and_hash(b"")
            if tamper:
                msg = msg[:-1] + bytes([msg[-1] ^ 1])
            out = bytes([relay.E2E_VERSION]) + msg
            await s.write(struct.pack(">H", len(out)) + out)
            recv, send = ss.split()
            c = relay.E2E(s, send, recv)
            self.confirm = await c.read_exactly(0) == b"" and await self._frame(s, recv)
            data = await c.read_exactly(70000)
            await c.write(hashlib.sha256(data).digest())
        return serve

    async def _frame(self, s, recv):
        sealed = await relay._read_record(s)
        return recv.decrypt(b"", sealed) == b""

    def handshake(self, tamper=False, wrong_host=False):
        host_priv, host_pub = relay.generate_key()
        cpriv, cpub = relay.generate_key()
        job = uuid.uuid4()

        async def main():
            server = await asyncio.start_server(self.responder(host_priv, host_pub, cpub, job, 2, tamper),
                                                "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            s = relay._Stream(reader, writer)
            pinned = relay.generate_key()[1] if wrong_host else host_pub
            try:
                c = await relay.E2E.handshake(s, cpriv, cpub, pinned, job, 2)
                data = os.urandom(70000)
                await c.write(data)
                self.assertEqual(await c.read_exactly(32), hashlib.sha256(data).digest())
            finally:
                s.close()
                server.close()
        asyncio.run(main())

    def test_round_trip_and_key_confirmation(self):
        self.handshake()
        self.assertTrue(self.confirm)

    def test_an_altered_reply_ends_the_stream(self):
        with self.assertRaises(relay.RelayError):
            self.handshake(tamper=True)

    def test_a_host_without_the_pinned_key_fails(self):
        with self.assertRaises(Exception):
            self.handshake(wrong_host=True)


class FakeClient:
    """Enough of Client for the relay sender and planner."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []
        self.timeout = 30.0

    def _request(self, method, path, body=None, query=None):
        return self._exchange(method, path, body)[0]

    def _exchange(self, method, path, body=None, query=None, idempotency_key="", timeout=None):
        self.calls.append((method, path, body))
        for (m, prefix), fn in self.routes.items():
            if m == method and path.startswith(prefix):
                out = fn(path, body)
                if isinstance(out, Exception):
                    raise out
                return out, {}
        raise PogoroError(404, "not_found", path)


def a_transfer(mode="durable", transport="relay"):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "a.bin")
    with open(p, "wb") as f:
        f.write(b"abc")
    t = relay.Transfer(transport, mode, relay.uploads_of({p: "/work/a.bin"}), "proj")
    t.relays = relay.RelayList(1, NOW - 60, 4_000_000_000, (relay.Relay("use1.relay.pogoro.net", 1, 1, "x"),
                                                           relay.Relay("usw1.relay.pogoro.net", 1, 1, "x")))
    t.ranked = ["use1.relay.pogoro.net", "usw1.relay.pogoro.net"]
    t.relay = True
    t.private, t.public = b"\x05" * 32, b"\x06" * 32
    t.manifest = relay.manifest_of(t.inputs)
    return t


JOB = str(uuid.uuid4())


class SenderFallbacks(unittest.TestCase):
    def reports(self, client):
        return [(b["path"], b["fallback"]) for m, p, b in client.calls if p.endswith("/transfer")]

    def test_relays_down_then_the_store_copy(self):
        tk = make_ticket(job=uuid.UUID(JOB), ckey=b"\x06" * 32, hkey=b"\x07" * 32)
        client = FakeClient({
            ("POST", f"/jobs/{JOB}/relay-ticket"): lambda p, b: {
                "ticket": base64.urlsafe_b64encode(tk).decode().rstrip("="), "attempt": 1,
                "peer_key": base64.b64encode(b"\x07" * 32).decode()},
            ("POST", f"/jobs/{JOB}/transfer"): lambda p, b: None,
        })

        async def down(r, **kw):
            raise relay.RelayError("unreachable")
        with mock.patch.object(relay, "open_relay", down):
            path = relay._Sender(client, a_transfer()).send(JOB)
        self.assertEqual(path, "store")
        reps = self.reports(client)
        # Per relay and round: two dial failures, then the relay given up; 3 rounds of 2 relays.
        self.assertEqual(reps, ([("relay", "relay_unavailable")] * 3) * 2 * 3 + [("store", "store")])
        tickets = [b for m, p, b in client.calls if p.endswith("/relay-ticket")]
        self.assertEqual({b["relay"] for b in tickets}, {"use1.relay.pogoro.net", "usw1.relay.pogoro.net"})
        self.assertEqual({(b["direction"], b["wait_s"]) for b in tickets}, {("input", 20)})

        with mock.patch.object(relay, "open_relay", down):
            with self.assertRaises(PogoroError) as cm:
                relay._Sender(FakeClient(client.routes), a_transfer(mode="direct")).send(JOB)
        self.assertEqual(cm.exception.code, "inputs_unavailable")

    def test_a_ticket_for_another_job_or_relay_is_refused(self):
        for tk in (make_ticket(ckey=b"\x06" * 32, hkey=b"\x07" * 32),
                   make_ticket(job=uuid.UUID(JOB), ckey=b"\x09" * 32, hkey=b"\x07" * 32),
                   make_ticket(job=uuid.UUID(JOB), ckey=b"\x06" * 32, hkey=b"\x07" * 32, crelay="evil.example.com")):
            client = FakeClient({("POST", f"/jobs/{JOB}/relay-ticket"): lambda p, b, tk=tk: {
                "ticket": base64.urlsafe_b64encode(tk).decode().rstrip("="), "attempt": 1,
                "peer_key": base64.b64encode(b"\x07" * 32).decode()}})
            opened = []

            async def never(r, **kw):
                opened.append(r)
                raise AssertionError("must not dial")
            with mock.patch.object(relay, "open_relay", never), self.assertRaises(relay.RelayError):
                relay._Sender(client, a_transfer())._send_via(JOB, "use1.relay.pogoro.net", [])
            self.assertEqual(opened, [])

    def test_409_and_a_finished_job_end_the_send(self):
        client = FakeClient({("POST", f"/jobs/{JOB}/relay-ticket"): lambda p, b: PogoroError(409, "conflict", "x")})
        self.assertEqual(relay._Sender(client, a_transfer()).send(JOB), "relay")
        polls = []
        client = FakeClient({("POST", f"/jobs/{JOB}/relay-ticket"): lambda p, b: polls.append(1),
                             ("GET", f"/jobs/{JOB}"): lambda p, b: {"status": "queued" if len(polls) < 3 else
                                                                    "succeeded"}})
        self.assertEqual(relay._Sender(client, a_transfer()).send(JOB), "relay")
        self.assertEqual(len(polls), 3)


class Planning(unittest.TestCase):
    def transfer(self, transport):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "a.bin")
        with open(p, "wb") as f:
            f.write(b"abc")
        return relay.Transfer(transport, "durable", relay.uploads_of({p: "/work/a.bin"}), "proj")

    def test_auto_falls_back_and_relay_refuses(self):
        cases = [
            ({("GET", "/relays"): lambda p, b: PogoroError(404, "not_found", "no")}, "does not offer"),
            ({("GET", "/relays"): lambda p, b: PogoroError(503, "unavailable", "down")}, "could not be fetched"),
            ({("GET", "/relays"): lambda p, b: {"signed": "e30=", "public_keys": []}}, "did not verify"),
        ]
        for routes, why in cases:
            with mock.patch.object(relay, "available", lambda: True):
                t = self.transfer("auto")
                t.plan(FakeClient(routes), stored_inputs=False)
                self.assertFalse(t.relay)
                self.assertIn(why, t.note)
                with self.assertRaisesRegex(relay.RelayError, why):
                    self.transfer("relay").plan(FakeClient(routes), stored_inputs=False)
        with mock.patch.object(relay, "available", lambda: True):
            t = self.transfer("auto")
            t.plan(FakeClient({}), stored_inputs=True)
        self.assertIn("stored artifacts", t.note)
        with mock.patch.object(relay, "available", lambda: False):
            t = self.transfer("auto")
            t.plan(FakeClient({}), stored_inputs=False)
            self.assertIn("pogoro[relay]", t.note)

    @unittest.skipUnless(HAVE_CRYPTO, "cryptography is not installed")
    def test_no_relay_answers(self):
        priv = Ed25519PrivateKey.generate()
        now = __import__("time").time()
        doc = sign_list(priv, a_list(issued_at=rfc3339(now - 60), expires_at=rfc3339(now + 3600)))
        routes = {("GET", "/relays"): lambda p, b: {"signed": base64.b64encode(doc).decode(),
                                                    "public_keys": [base64.b64encode(pub_of(priv)).decode()]}}

        def no(r):
            raise OSError("refused")
        with mock.patch.object(relay, "probe", no):
            t = self.transfer("auto")
            t.plan(FakeClient(routes), stored_inputs=False)
            self.assertIn("no relay on the list answered", t.note)
        with mock.patch.object(relay, "probe", lambda r: 0.2 if r.name.startswith("use1") else 0.1):
            t = self.transfer("relay")
            t.plan(FakeClient(routes), stored_inputs=False)
            self.assertTrue(t.relay)
            self.assertEqual(t.ranked, ["usw1.relay.pogoro.net", "use1.relay.pogoro.net"])
            self.assertEqual(len(t.public), 32)
            body = t.attach(FakeClient({("GET", "/artifacts"): lambda p, b: {"artifacts": [
                {"name": t.uploads[0].artifact, "project_id": "proj", "version": "v1", "digest": "sha256:x"}]}}),
                {"inputs": t.inputs})
            self.assertEqual((body["transport"], body["inputs_mode"]), ("relay", "durable"))
            self.assertEqual(relay.decode_key(body["relay_client_key"]), t.public)
            # A job that can run as parts, or that also takes stored
            # artifacts, is a store job: auto falls back, relay refuses.
            with self.assertRaisesRegex(relay.RelayError, "parts"):
                t.attach(FakeClient({}), {"inputs": t.inputs, "splittable": True})
            ta = self.transfer("auto")
            ta.plan(FakeClient(routes), stored_inputs=False)
            uploaded = []
            fake = FakeClient({("GET", "/artifacts"): lambda p, b: {"artifacts": []}})
            fake.upload_file = lambda proj, name, path, version: uploaded.append((proj, name, version))
            body = ta.attach(fake, {"inputs": ta.inputs + [{"artifact": "pkgs", "path": "/opt/pkgs"}]})
            self.assertNotIn("transport", body)
            self.assertIn("stored artifacts", ta.note)
            self.assertEqual(uploaded, [("proj", ta.uploads[0].artifact, "v1")])
            # A second job gets a second key.
            t2 = self.transfer("relay")
            t2.plan(FakeClient(routes), stored_inputs=False)
            self.assertNotEqual(t2.public, t.public)


class RunArguments(unittest.TestCase):
    def setUp(self):
        self.c = Client("http://127.0.0.1:9", "pgr_k_test")

    def test_checked_before_anything_is_sent(self):
        with self.assertRaisesRegex(ValueError, "transport must be"):
            self.c.run("true", transport="quic")
        with self.assertRaisesRegex(ValueError, "inputs_mode goes only"):
            self.c.run("true", inputs_mode="direct")
        with self.assertRaisesRegex(ValueError, "inputs_mode must be"):
            self.c.run("true", transport="auto", inputs_mode="fast")
        with self.assertRaisesRegex(ValueError, "this run has none"):
            self.c.run("true", transport="relay")
        with self.assertRaisesRegex(ValueError, "set by run"):
            self.c.run("true", transport="auto", relay_client_key="x")
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            self.c.run("true", uploads={"/nonexistent/file": "/work/x"}, project_id="p")


if __name__ == "__main__":
    unittest.main()
