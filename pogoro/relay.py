"""Relayed transfer of job inputs.

`client.run(..., uploads={"data.csv": "/work/data.csv"}, transport="relay")`
streams the uploaded files straight to the host that claims the job, through
a Pogoro relay and encrypted end to end with a key made for this job only,
instead of uploading them to the store first. Neither side learns the other's
IP address: this client dials only relays named on the coordinator-signed
relay list, by name, and the host does the same.

This module speaks the same protocol as the `pgr` CLI, byte for byte:

- The relay list from GET /v1/relays is verified (Ed25519, domain separated
  with "pogoro relay list v1", key ids "rk-" + 8 bytes of SHA-256) with the
  keys in PGR_RELAY_TICKET_PUBLIC_KEYS when set, else the keys the coordinator
  names. Only names on a list that verifies and has not expired are ever
  dialed; an IP literal is never a relay name.
- Relays are ranked by TCP connect time and reached over TLS 1.3 on TCP (the
  path the CLI uses when QUIC fails), ALPN "pgr-relay/1", authenticated
  only by the SHA-256 pin of the relay's SubjectPublicKeyInfo from the list.
  QUIC is not used: Python has no mature QUIC library this package already
  depends on, and every relay serves the same framing over TLS.
- A connection sends one hello ("PGRL", version, kind, ticket) and waits for
  one status byte; then the stream is a pipe to the host. On it the client
  runs Noise_KK_25519_AESGCM_SHA256 as initiator (its static key is the per-job
  key, the host's is the transfer key the coordinator pins), sends one empty
  key-confirmation frame, and the xfer framing moves the files in 4 MiB chunks
  with offsets, at most 4 unacknowledged, resuming on a new stream (with a new
  ticket) from the last offset the host acknowledged.
- After every relay failed three rounds, durable inputs are left to the store
  copy and direct ones fail; each fallback is reported with
  POST /v1/jobs/{id}/transfer.

It needs the `cryptography` package: `pip install "pogoro[relay]"`. Without
it, transport="auto" uses the store and transport="relay" refuses.

Job outputs still come back through the store.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import calendar
import dataclasses
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import socket
import ssl
import struct
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from typing import (TYPE_CHECKING, Any, Awaitable, BinaryIO, Callable, Dict, Iterable, List, Mapping, Optional,
                    Sequence, Tuple, TypeVar, Union)

from . import _env
from .uploads import input_path_ok

if TYPE_CHECKING:  # pragma: no cover
    from .client import Client
    from .models import Job

__all__ = [
    "TRANSPORT_STORE", "TRANSPORT_RELAY", "TRANSPORT_AUTO", "INPUTS_DURABLE", "INPUTS_DIRECT",
    "RelayError", "Relay", "RelayList", "verify_relay_list", "parse_public_keys", "valid_name",
    "upload_name", "resolver", "available",
]

log = logging.getLogger("pogoro.relay")

# Values of run(transport=...).
TRANSPORT_STORE = "store"
TRANSPORT_RELAY = "relay"
TRANSPORT_AUTO = "auto"
TRANSPORTS = (TRANSPORT_STORE, TRANSPORT_RELAY, TRANSPORT_AUTO)

# Values of run(inputs_mode=...).
INPUTS_DURABLE = "durable"
INPUTS_DIRECT = "direct"

# relaykey.
ENV_PUBLIC_KEYS = "RELAY_TICKET_PUBLIC_KEYS"  # PGR_RELAY_TICKET_PUBLIC_KEYS
DOMAIN_TICKET = b"pogoro relay ticket v1"
DOMAIN_RELAY_LIST = b"pogoro relay list v1"
KEY_ID_SIZE = 8

# relaylist.
MAX_RELAYS = 64
MAX_DOC_BYTES = 64 << 10
MAX_VALIDITY_S = 30 * 24 * 3600
REGIONS = ("", "east", "central", "south", "west")

# ticket.
TICKET_TTL_S = 60
TICKET_MAX_BYTES = 1 << 40
TICKET_MAX_ENCODED = 4 + KEY_ID_SIZE + 16 + 2 + 16 + 16 + 1 + 2 * (1 + 253) + 32 + 32 + 8 + 8 + 8 + 16 + 64
ROLE_CLIENT = 1
ROLE_HOST = 2

# wire.
ALPN = "pgr-relay/1"
WIRE_VERSION = 1
KIND_JOIN = 1
STATUS_TEXT = ("ok", "ticket refused", "ticket expired", "ticket already used", "ticket is for another relay",
               "this side of the splice is already connected", "rate limited",
               "connection from outside the allowed countries", "the other side did not join in time",
               "relay could not reach the host's relay", "relay shutting down")
STATUS_PEER_TIMEOUT = 8

# e2e.
E2E_VERSION = 1
NOISE_PROTOCOL = b"Noise_KK_25519_AESGCM_SHA256"
TAG_SIZE = 16
MAX_PAYLOAD = 65535 - TAG_SIZE

# xfer.
CHUNK_SIZE = 4 << 20
DEFAULT_WINDOW = 4
MAX_PATH_BYTES = 1024
MAX_NAME_BYTES = 255
MSG_STATE, MSG_DATA, MSG_ACK, MSG_DONE, MSG_ERROR = 1, 2, 3, 4, 5
CODE_PROTOCOL, CODE_DIGEST_MISMATCH, CODE_LIMIT, CODE_LOCAL = 1, 2, 3, 4
CODE_TEXT = {CODE_PROTOCOL: "protocol", CODE_DIGEST_MISMATCH: "input_digest_mismatch", CODE_LIMIT: "limit",
             CODE_LOCAL: "local_error"}

# Timeouts and rounds of a relayed transfer.
TLS_TIMEOUT_S = 10.0
JOIN_TIMEOUT_S = 90.0
PROBE_TIMEOUT_S = 3.0
# Seconds a relay stream may go with nothing moving either way.
IDLE_TIMEOUT_S = 60.0
# How long a failed delivery waits for the store copy to stop.
COPY_STOP_WAIT_S = 5.0
# The longest a whole delivery may take.
DELIVERY_TIMEOUT_S = 6 * 3600.0
ROUNDS = 3
TICKET_WAIT_S = 20
TICKET_HTTP_TIMEOUT_S = 40.0

# Fallback reasons a client reports.
REASON_RELAY_UNAVAILABLE = "relay_unavailable"
REASON_REFUSED = "refused"
REASON_PEER_TIMEOUT = "peer_timeout"
REASON_STORE = "store"

# Statuses in which a job may still take relayed inputs.
AWAITING_INPUTS = ("queued", "assigned", "receiving")

UPLOAD_VERSION = "v1"
UPLOAD_DIGEST_CHARS = 16

# Name resolution for relay names: name -> addresses. None uses the system
# resolver. Only ever called with a name on the verified relay list (a test
# hook).
resolver: Optional[Callable[[str], List[str]]] = None

T = TypeVar("T")


class RelayError(Exception):
    """A relay, the relay list or the relayed stream failed."""


class _NotRelay(RelayError):
    pass


class _StatusError(RelayError):
    def __init__(self, status: int):
        self.status = status
        text = STATUS_TEXT[status] if status < len(STATUS_TEXT) else f"status {status}"
        super().__init__("relay: " + text)


class _HandshakeError(RelayError):
    def __init__(self) -> None:
        super().__init__("e2e: the other end of the relayed stream did not prove the pinned key")


class _ProtocolError(RelayError):
    pass


class _RemoteError(RelayError):
    def __init__(self, code: int):
        self.code = code
        super().__init__("xfer: the other end stopped the transfer: " + CODE_TEXT.get(code, "unknown"))


class _DigestMismatch(RelayError):
    pass


class _InputsDone(Exception):
    """The job no longer takes relayed inputs (they arrived, it fell back to the
    store copy, or it ended)."""


def available() -> bool:
    """Whether the optional `cryptography` dependency (pogoro[relay]) is installed."""
    try:
        import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401
        import cryptography.hazmat.primitives.asymmetric.ed25519  # noqa: F401
        import cryptography.hazmat.primitives.asymmetric.x25519  # noqa: F401
    except ImportError:
        return False
    return True


# ---------------------------------------------------------------- base64 --

def _b64_any(text: str) -> bytes:
    """Standard, raw standard, URL or raw URL base64."""
    text = text.strip()
    for alphabet, padded in ((b"+/", True), (b"+/", False), (b"-_", True), (b"-_", False)):
        other = b"-_" if alphabet == b"+/" else b"+/"
        raw = text.encode("ascii", "replace")
        if any(c in raw for c in other) or (padded and len(raw) % 4) or (not padded and b"=" in raw):
            continue
        try:
            s = raw if padded else raw + b"=" * (-len(raw) % 4)
            return base64.b64decode(s, altchars=alphabet, validate=True)
        except (binascii.Error, ValueError):
            continue
    raise ValueError("not valid base64")


def _b64_std(text: str) -> bytes:
    """Go's base64.StdEncoding: padded, the + and / alphabet."""
    try:
        return base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, ValueError, UnicodeEncodeError):
        raise ValueError("not standard base64") from None


def encode_key(key: bytes) -> str:
    """A 32-byte X25519 public key as padded standard base64."""
    return base64.b64encode(key).decode("ascii")


def decode_key(text: str) -> bytes:
    """32 bytes of any base64 alphabet; the all-zero key is refused."""
    try:
        b = _b64_any(text)
    except ValueError:
        b = b""
    if len(b) != 32 or b == bytes(32):
        raise RelayError("relay key: want 32 bytes, base64")
    return b


# --------------------------------------------------------------- relaykey --

def key_id(pub: bytes) -> str:
    """The key id: "rk-" and the first 8 bytes of SHA-256, hex."""
    return "rk-" + hashlib.sha256(pub).digest()[:KEY_ID_SIZE].hex()


def _parse_key_id(s: str) -> str:
    raw = s.strip()
    if not raw.startswith("rk-"):
        raise RelayError(f"relay key id {s!r}: want rk- and 16 hex characters")
    try:
        b = bytes.fromhex(raw[3:])
    except ValueError:
        b = b""
    if len(b) != KEY_ID_SIZE or len(raw) != 3 + 2 * KEY_ID_SIZE:
        raise RelayError(f"relay key id {s!r}: want rk- and 16 hex characters")
    return "rk-" + b.hex()


def parse_public_keys(text: str) -> List[bytes]:
    """Comma-separated base64 Ed25519 public keys."""
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            raw = _b64_any(part)
        except ValueError:
            raw = b""
        if len(raw) != 32:
            raise ValueError(f"PGR_{ENV_PUBLIC_KEYS}: {part!r} is not a base64 32-byte ed25519 public key")
        out.append(raw)
    return out


def _verify_signature(keys: Sequence[bytes], kid: str, domain: bytes, msg: bytes, sig: bytes) -> None:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    by_id = {key_id(k): k for k in keys if len(k) == 32}
    pub = by_id.get(kid)
    if pub is None:
        raise RelayError("relay key: unknown key id")
    try:
        if len(sig) != 64:
            raise InvalidSignature()
        Ed25519PublicKey.from_public_bytes(pub).verify(sig, domain + b"\x00" + msg)
    except InvalidSignature:
        raise RelayError("relay key: signature invalid") from None


# -------------------------------------------------------------- relaylist --

def valid_name(name: str) -> None:
    """A lowercase DNS name of at least two labels whose
    last label is not numeric. IP literals in any spelling are refused."""
    if not isinstance(name, str) or not name or len(name) > 253:
        raise RelayError(f"relay name {name!r}: want a DNS name of 1 to 253 characters")
    try:
        ipaddress.ip_address(name.strip("[]"))
    except ValueError:
        pass
    else:
        raise RelayError(f"relay name {name!r}: an IP address is not a relay name")
    labels = name.split(".")
    if len(labels) < 2:
        raise RelayError(f"relay name {name!r}: want a fully qualified name")
    for label in labels:
        if not label or len(label) > 63 or label[0] == "-" or label[-1] == "-":
            raise RelayError(f"relay name {name!r}: bad label")
        if any(not ("a" <= c <= "z" or "0" <= c <= "9" or c == "-") for c in label):
            raise RelayError(f"relay name {name!r}: only lowercase letters, digits, hyphens and dots")
    last = labels[-1]
    # Go: strconv.ParseUint(last, 10, 64) succeeds, or a 0x prefix.
    if (last.isdigit() and int(last) < 1 << 64) or last.startswith("0x"):
        raise RelayError(f"relay name {name!r}: numeric top label")


_RFC3339 = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(\.\d+)?(Z|[+-]\d{2}:\d{2})$")
_ZERO_TIME = -62135596800.0  # 0001-01-01T00:00:00Z, Go's zero time


def _parse_time(v: Any) -> float:
    """A Go time.Time in JSON (RFC 3339) as seconds since the epoch."""
    if not isinstance(v, str):
        raise RelayError("relaylist: a time must be an RFC 3339 string")
    m = _RFC3339.match(v)
    if not m:
        raise RelayError(f"relaylist: time {v!r} is not RFC 3339")
    y, mo, d, h, mi, s = (int(x) for x in m.groups()[:6])
    if not (1 <= mo <= 12 and 1 <= d <= 31 and h <= 23 and mi <= 59 and s <= 59):
        raise RelayError(f"relaylist: time {v!r} is out of range")
    t = float(calendar.timegm((y, mo, d, h, mi, s, 0, 0, 0)))
    if m.group(7):
        t += float("0" + m.group(7))
    zone = m.group(8)
    if zone != "Z":
        off = int(zone[1:3]) * 3600 + int(zone[4:6]) * 60
        t -= off if zone[0] == "+" else -off
    return t


@dataclass(frozen=True)
class Relay:
    """One relay on the signed list."""
    name: str
    quic_port: int
    tls_port: int
    key_pin: str
    region: str = ""


@dataclass(frozen=True)
class RelayList:
    """A verified relay list."""
    serial: int
    issued_at: float
    expires_at: float
    relays: Tuple[Relay, ...]

    def lookup(self, name: str) -> Optional[Relay]:
        for r in self.relays:
            if r.name == name:
                return r
        return None

    def relay(self, name: str, now: Optional[float] = None) -> Relay:
        """The listed relay named `name`. Anything else
        (an IP literal, an unlisted name, any name once the list expired) is
        refused, so no other address can ever be dialed."""
        if (time.time() if now is None else now) >= self.expires_at:
            raise _NotRelay("relaylist: relay list expired or not yet valid")
        try:
            valid_name(name)
        except RelayError:
            raise _NotRelay("relaylist: not a relay on the signed relay list") from None
        r = self.lookup(name)
        if r is None:
            raise _NotRelay("relaylist: not a relay on the signed relay list")
        return r


def _strict_object(v: Any, fields: Mapping[str, type], what: str) -> Dict[str, Any]:
    if not isinstance(v, dict):
        raise RelayError(f"relaylist: {what} must be a JSON object")
    for k, val in v.items():
        if k not in fields:
            raise RelayError(f"relaylist: json: unknown field {k!r}")
        want = fields[k]
        if val is None:
            continue
        if want is int and (not isinstance(val, int) or isinstance(val, bool)):
            raise RelayError(f"relaylist: {what}.{k} must be an integer")
        if want is not int and not isinstance(val, want):
            raise RelayError(f"relaylist: {what}.{k} has the wrong type")
    return v


def _validate_list(lst: RelayList) -> None:
    """Validate a relay list."""
    if lst.serial <= 0:
        raise RelayError("relaylist: serial must be positive")
    if lst.issued_at == _ZERO_TIME or not lst.expires_at > lst.issued_at or \
            lst.expires_at - lst.issued_at > MAX_VALIDITY_S:
        raise RelayError("relaylist: validity must be positive and at most 720h0m0s")
    if not 1 <= len(lst.relays) <= MAX_RELAYS:
        raise RelayError(f"relaylist: want 1 to {MAX_RELAYS} relays")
    seen = set()
    for r in lst.relays:
        valid_name(r.name)
        if r.name in seen:
            raise RelayError(f"relaylist: {r.name} listed twice")
        seen.add(r.name)
        if not (1 <= r.quic_port <= 65535 and 1 <= r.tls_port <= 65535):
            raise RelayError(f"relaylist: {r.name}: ports must be 1 to 65535")
        try:
            pin = _b64_std(r.key_pin)
        except ValueError:
            pin = b""
        if len(pin) != 32:
            raise RelayError(f"relaylist: {r.name}: key_pin must be a base64 SHA-256")
        if r.region not in REGIONS:
            raise RelayError(f"relaylist: {r.name}: region must be east, central, south or west")


def verify_relay_list(doc: bytes, keys: Sequence[bytes], now: Optional[float] = None) -> RelayList:
    """Check a signed relay list document against `keys` and
    return the list it carries; `now` must fall inside its validity."""
    now = time.time() if now is None else now
    if len(doc) > MAX_DOC_BYTES:
        raise RelayError(f"relaylist: document over {MAX_DOC_BYTES} bytes")
    try:
        signed = json.loads(doc)
    except (ValueError, UnicodeDecodeError) as e:
        raise RelayError(f"relaylist: {e}") from None
    signed = _strict_object(signed, {"key_id": str, "payload": str, "signature": str}, "document")
    kid = _parse_key_id(signed.get("key_id") or "")
    try:
        payload = _b64_std(signed.get("payload") or "")
    except ValueError:
        raise RelayError("relaylist: payload is not base64") from None
    try:
        sig = _b64_std(signed.get("signature") or "")
    except ValueError:
        raise RelayError("relaylist: signature is not base64") from None
    _verify_signature(keys, kid, DOMAIN_RELAY_LIST, payload, sig)
    try:
        body = json.loads(payload)
    except (ValueError, UnicodeDecodeError) as e:
        raise RelayError(f"relaylist: {e}") from None
    body = _strict_object(body, {"serial": int, "issued_at": str, "expires_at": str, "relays": list}, "list")
    relays = []
    for item in body.get("relays") or []:
        r = _strict_object(item, {"name": str, "quic_port": int, "tls_port": int, "key_pin": str, "region": str},
                           "relay")
        relays.append(Relay(name=r.get("name") or "", quic_port=r.get("quic_port") or 0,
                            tls_port=r.get("tls_port") or 0, key_pin=r.get("key_pin") or "",
                            region=r.get("region") or ""))
    zero = "0001-01-01T00:00:00Z"
    lst = RelayList(serial=body.get("serial") or 0, issued_at=_parse_time(body.get("issued_at") or zero),
                    expires_at=_parse_time(body.get("expires_at") or zero), relays=tuple(relays))
    _validate_list(lst)
    if now < lst.issued_at - 300 or not now < lst.expires_at:
        raise RelayError("relaylist: relay list expired or not yet valid")
    return lst


def verify_response(resp: Mapping[str, Any], pinned: Sequence[bytes], now: Optional[float] = None) -> RelayList:
    """Verify GET /v1/relays's answer with the pinned keys
    (PGR_RELAY_TICKET_PUBLIC_KEYS), else the keys the coordinator names."""
    keys = list(pinned)
    if not keys:
        for s in resp.get("public_keys") or []:
            keys.extend(parse_public_keys(str(s)))
    if not keys:
        raise RelayError("relay list: no key to verify it with")
    try:
        doc = _b64_std(str(resp.get("signed") or ""))
    except ValueError:
        raise RelayError("relay list: signed is not base64") from None
    return verify_relay_list(doc, keys, now)


# ------------------------------------------------------------ certificates --

def _der(buf: bytes, off: int) -> Tuple[int, int, int]:
    """(tag, content start, end) of the DER element at off."""
    if off + 2 > len(buf):
        raise RelayError("relay certificate: truncated")
    tag, ln = buf[off], buf[off + 1]
    start = off + 2
    if ln & 0x80:
        n = ln & 0x7F
        if n == 0 or n > 4 or start + n > len(buf):
            raise RelayError("relay certificate: bad length")
        ln = int.from_bytes(buf[start:start + n], "big")
        start += n
    end = start + ln
    if end > len(buf):
        raise RelayError("relay certificate: truncated")
    return tag, start, end


def spki_of(cert_der: bytes) -> bytes:
    """The raw SubjectPublicKeyInfo of an X.509 certificate (Go's
    x509.Certificate.RawSubjectPublicKeyInfo), read straight from the DER."""
    tag, start, _ = _der(cert_der, 0)
    if tag != 0x30:
        raise RelayError("relay certificate: not a certificate")
    tag, off, tbs_end = _der(cert_der, start)
    if tag != 0x30:
        raise RelayError("relay certificate: no tbsCertificate")
    tag, _, end = _der(cert_der, off)
    if tag == 0xA0:  # [0] version
        off = end
    # serialNumber, signature, issuer, validity, subject
    for _ in range(5):
        _, _, end = _der(cert_der, off)
        off = end
    tag, _, end = _der(cert_der, off)
    if tag != 0x30 or end > tbs_end:
        raise RelayError("relay certificate: no subjectPublicKeyInfo")
    return cert_der[off:end]


def key_pin(cert_der: bytes) -> str:
    """Base64 SHA-256 of the certificate's SubjectPublicKeyInfo."""
    return base64.b64encode(hashlib.sha256(spki_of(cert_der)).digest()).decode("ascii")


# ----------------------------------------------------------------- ticket --

@dataclass(frozen=True)
class Ticket:
    """The fields of a splice ticket its holder reads."""
    job_id: uuid.UUID
    attempt: int
    role: int
    client_relay: str
    host_relay: str
    client_key: bytes
    host_key: bytes
    max_bytes: int
    expires_at: int

    @property
    def relay(self) -> str:
        return self.client_relay if self.role == ROLE_CLIENT else self.host_relay


def ticket_from_string(s: str) -> bytes:
    """Base64url without padding."""
    if len(s) > (TICKET_MAX_ENCODED * 8 + 5) // 6 or not re.fullmatch(r"[A-Za-z0-9_-]*", s) or len(s) % 4 == 1:
        raise RelayError("ticket: malformed")
    try:
        return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
    except (binascii.Error, ValueError):
        raise RelayError("ticket: malformed") from None


def parse_ticket(raw: bytes) -> Ticket:
    """Decode a ticket without checking its signature (the relay
    does that); the holder reads which relay to join and the bound keys."""
    bad = RelayError("ticket: malformed")
    if len(raw) > TICKET_MAX_ENCODED or len(raw) < 4 + 64:
        raise bad
    body = raw[:-64]
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(body):
            raise bad
        out = body[pos:pos + n]
        pos += n
        return out
    if take(4) != b"PRT1":
        raise bad
    take(KEY_ID_SIZE)
    job = take(16)
    attempt = struct.unpack(">H", take(2))[0]
    node, lease = take(16), take(16)
    role = take(1)[0]
    client_relay = take(take(1)[0]).decode("latin-1")
    host_relay = take(take(1)[0]).decode("latin-1")
    client_key, host_key = take(32), take(32)
    max_bytes, issued, expires = struct.unpack(">qqq", take(24))
    take(16)
    if pos != len(body):
        raise bad
    zero = bytes(16)
    try:
        valid_name(client_relay)
        valid_name(host_relay)
    except RelayError:
        raise bad from None
    if job == zero or node == zero or lease == zero or not 1 <= attempt <= 0xFFFF or role not in (ROLE_CLIENT, ROLE_HOST) \
            or client_key == bytes(32) or host_key == bytes(32) or not 0 < max_bytes <= TICKET_MAX_BYTES \
            or expires - issued != TICKET_TTL_S:
        raise bad
    return Ticket(job_id=uuid.UUID(bytes=job), attempt=attempt, role=role, client_relay=client_relay,
                  host_relay=host_relay, client_key=client_key, host_key=host_key, max_bytes=max_bytes,
                  expires_at=expires)


# ------------------------------------------------------------------- e2e ---

class _Cipher:
    """A Noise CipherState with AES-256-GCM (nonce: 4 zero bytes and a 64-bit
    big-endian counter)."""

    def __init__(self, key: Optional[bytes]):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        self._aead = AESGCM(key[:32]) if key is not None else None
        self.n = 0

    @property
    def has_key(self) -> bool:
        return self._aead is not None

    def _nonce(self) -> bytes:
        if self.n >= (1 << 64) - 1:
            raise RelayError("e2e: nonce exhausted")
        return b"\x00\x00\x00\x00" + self.n.to_bytes(8, "big")

    def encrypt(self, ad: bytes, plaintext: bytes) -> bytes:
        assert self._aead is not None
        out = self._aead.encrypt(self._nonce(), plaintext, ad or None)
        self.n += 1
        return out

    def decrypt(self, ad: bytes, ciphertext: bytes) -> bytes:
        from cryptography.exceptions import InvalidTag
        assert self._aead is not None
        try:
            out = self._aead.decrypt(self._nonce(), ciphertext, ad or None)
        except InvalidTag:
            raise _HandshakeError() from None
        self.n += 1
        return out


def _hkdf2(ck: bytes, ikm: bytes) -> Tuple[bytes, bytes]:
    temp = hmac.new(ck, ikm, hashlib.sha256).digest()
    out1 = hmac.new(temp, b"\x01", hashlib.sha256).digest()
    out2 = hmac.new(temp, out1 + b"\x02", hashlib.sha256).digest()
    return out1, out2


class _Symmetric:
    """The Noise SymmetricState with SHA-256."""

    def __init__(self, protocol: bytes):
        self.h = protocol.ljust(32, b"\x00") if len(protocol) <= 32 else hashlib.sha256(protocol).digest()
        self.ck = self.h
        self.cs = _Cipher(None)

    def mix_hash(self, data: bytes) -> None:
        self.h = hashlib.sha256(self.h + data).digest()

    def mix_key(self, ikm: bytes) -> None:
        self.ck, k = _hkdf2(self.ck, ikm)
        self.cs = _Cipher(k)

    def encrypt_and_hash(self, plaintext: bytes) -> bytes:
        out = self.cs.encrypt(self.h, plaintext) if self.cs.has_key else plaintext
        self.mix_hash(out)
        return out

    def decrypt_and_hash(self, ciphertext: bytes) -> bytes:
        out = self.cs.decrypt(self.h, ciphertext) if self.cs.has_key else ciphertext
        self.mix_hash(ciphertext)
        return out

    def split(self) -> Tuple[_Cipher, _Cipher]:
        k1, k2 = _hkdf2(self.ck, b"")
        return _Cipher(k1), _Cipher(k2)


def generate_key() -> Tuple[bytes, bytes]:
    """A fresh X25519 key pair (private, public): one per job."""
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
    k = X25519PrivateKey.generate()
    return (k.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()),
            k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))


def _dh(private: bytes, public: bytes) -> bytes:
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    try:
        return X25519PrivateKey.from_private_bytes(private).exchange(X25519PublicKey.from_public_bytes(public))
    except ValueError:
        raise _HandshakeError() from None


def prologue(job_id: uuid.UUID, attempt: int) -> bytes:
    """The end-to-end prologue: binds the stream to one job attempt."""
    return b"pogoro relay transfer v1\x00" + job_id.bytes + struct.pack(">H", attempt)


class _Stream:
    """A byte stream over asyncio's reader and writer."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader, self.writer = reader, writer
        self.last = time.monotonic()  # the last time a byte moved, either way

    idle = IDLE_TIMEOUT_S

    async def _moving(self, aw: Awaitable[T]) -> T:
        """Await `aw` while bytes keep moving on the stream in either
        direction; RelayError once nothing has moved for `idle` seconds."""
        task = asyncio.ensure_future(aw)
        try:
            while True:
                left = self.idle - (time.monotonic() - self.last)
                if left <= 0:
                    raise RelayError(f"relay: nothing moved for {self.idle:.0f} s")
                done, _ = await asyncio.wait({task}, timeout=left)
                if done:
                    self.last = time.monotonic()
                    return task.result()
        finally:
            if not task.done():
                task.cancel()

    async def read_exactly(self, n: int) -> bytes:
        try:
            return await self._moving(self.reader.readexactly(n))
        except asyncio.IncompleteReadError:
            raise ConnectionError("relay stream closed") from None

    async def write(self, data: bytes) -> None:
        self.writer.write(data)
        await self._moving(self.writer.drain())

    def close(self) -> None:
        try:
            self.writer.close()
        except Exception:  # noqa: BLE001 - closing a dead link
            pass


async def _read_record(s: _Stream) -> bytes:
    n = struct.unpack(">H", await s.read_exactly(2))[0]
    return await s.read_exactly(n)


class E2E:
    """One end-to-end encrypted stream, client side."""

    def __init__(self, raw: _Stream, send: _Cipher, recv: _Cipher):
        self.raw, self._send, self._recv = raw, send, recv
        self._buf = b""

    @classmethod
    async def handshake(cls, raw: _Stream, local_private: bytes, local_public: bytes, remote: bytes,
                        job_id: uuid.UUID, attempt: int) -> "E2E":
        """Noise_KK_25519_AESGCM_SHA256 as initiator, then key confirmation."""
        if remote == bytes(32):
            raise RelayError("e2e: no pinned remote key")
        ss = _Symmetric(NOISE_PROTOCOL)
        ss.mix_hash(prologue(job_id, attempt))
        ss.mix_hash(local_public)  # -> s
        ss.mix_hash(remote)        # <- s
        # -> e, es, ss
        e_priv, e_pub = generate_key()
        msg = e_pub
        ss.mix_hash(e_pub)
        ss.mix_key(_dh(e_priv, remote))
        ss.mix_key(_dh(local_private, remote))
        msg += ss.encrypt_and_hash(b"")
        out = bytes([E2E_VERSION]) + msg
        await raw.write(struct.pack(">H", len(out)) + out)
        # <- e, ee, se
        rec = await _read_record(raw)
        if len(rec) < 1 or rec[0] != E2E_VERSION or len(rec) < 1 + 32 + TAG_SIZE:
            raise _HandshakeError()
        re_pub = rec[1:33]
        ss.mix_hash(re_pub)
        ss.mix_key(_dh(e_priv, re_pub))
        ss.mix_key(_dh(local_private, re_pub))
        ss.decrypt_and_hash(rec[33:])
        send, recv = ss.split()
        c = cls(raw, send, recv)
        # Key confirmation: the host reads this before it accepts the stream.
        await c._write_frames([b""])
        return c

    async def _write_frames(self, parts: Iterable[bytes]) -> None:
        out = bytearray()
        for p in parts:
            sealed = self._send.encrypt(b"", p)
            out += struct.pack(">H", len(sealed))
            out += sealed
        await self.raw.write(bytes(out))

    async def write(self, data: Union[bytes, bytearray, memoryview]) -> None:
        """Seal `data` in frames of at most MAX_PAYLOAD bytes."""
        view = memoryview(data)
        await self._write_frames(bytes(view[i:i + MAX_PAYLOAD]) for i in range(0, len(view), MAX_PAYLOAD))

    async def read_exactly(self, n: int) -> bytes:
        while len(self._buf) < n:
            sealed = await _read_record(self.raw)
            if len(sealed) < TAG_SIZE:
                raise _HandshakeError()
            self._buf += self._recv.decrypt(b"", sealed)
        out, self._buf = self._buf[:n], self._buf[n:]
        return out


# ------------------------------------------------------------------- xfer --

@dataclass(frozen=True)
class File:
    """One transfer manifest entry: a path under /work, its size and SHA-256."""
    path: str
    size: int
    sha256: bytes


def validate_path(p: str) -> None:
    """The artifact name rules, and no colon."""
    def bad(why: str) -> RelayError:
        return RelayError(f"xfer: path not allowed: {p!r}: {why}")
    try:
        raw = p.encode("utf-8")
    except UnicodeEncodeError:
        raise bad("not UTF-8") from None
    if not p or len(raw) > MAX_PATH_BYTES:
        raise bad(f"want 1 to {MAX_PATH_BYTES} bytes")
    if p.startswith("/") or p.endswith("/") or "//" in p:
        raise bad("absolute, trailing or doubled slash")
    if "\\" in p or ":" in p:
        raise bad("backslash or colon")
    if any(ord(c) < 0x20 or ord(c) == 0x7F or 0x80 <= ord(c) < 0xA0 for c in p):
        raise bad("control character")
    for seg in p.split("/"):
        if seg in (".", ".."):
            raise bad("dot segment")
        if len(seg.encode("utf-8")) > MAX_NAME_BYTES:
            raise bad(f"a segment over {MAX_NAME_BYTES} bytes")


def manifest_of(inputs: Sequence[Mapping[str, Any]]) -> List[File]:
    """The transfer manifest of a
    relayed job's inputs, in order, each under its path relative to /work."""
    out: List[File] = []
    for e in inputs:
        path = str(e.get("path") or "")
        if not input_path_ok(path):
            raise RelayError(f"input path {path!r} is not allowed")
        rel = path[len("/work/"):] if path.startswith("/work/") else path
        validate_path(rel)
        try:
            digest = bytes.fromhex(str(e.get("sha256") or "").strip())
        except ValueError:
            digest = b""
        if len(digest) != 32:
            raise RelayError(f"input {path!r}: sha256 must be 64 hex characters")
        size = e.get("size")
        if not isinstance(size, int) or size < 0:
            raise RelayError(f"input {path!r}: size must be a non-negative integer")
        out.append(File(rel, size, digest))
    seen = set()
    for f in out:
        key = f.path.lower()
        if key in seen:
            raise RelayError(f"xfer: path not allowed: {f.path!r} named twice")
        seen.add(key)
    for f in out:
        key = f.path.lower()
        i = key.find("/")
        while i >= 0:
            if key[:i] in seen:
                raise RelayError(f"xfer: path not allowed: {f.path!r} is under the file {key[:i]!r}")
            i = key.find("/", i + 1)
    return out


async def _read_message(c: E2E, max_files: int) -> Tuple[int, Any]:
    """One receiver message: (type, value)."""
    typ = (await c.read_exactly(1))[0]
    if typ == MSG_STATE:
        count = struct.unpack(">I", await c.read_exactly(4))[0]
        if count > max_files:
            raise _ProtocolError(f"xfer: protocol violation: state for {count} files")
        raw = await c.read_exactly(8 * count)
        return typ, list(struct.unpack(f">{count}Q", raw))
    if typ == MSG_DATA:
        file, offset, length = struct.unpack(">IQI", await c.read_exactly(16))
        if length == 0 or length > CHUNK_SIZE:
            raise _ProtocolError(f"xfer: protocol violation: chunk of {length} bytes")
        return typ, (file, offset, length)
    if typ == MSG_ACK:
        return typ, struct.unpack(">IQ", await c.read_exactly(12))
    if typ == MSG_DONE:
        return typ, None
    if typ == MSG_ERROR:
        return typ, (await c.read_exactly(1))[0]
    raise _ProtocolError(f"xfer: protocol violation: message type {typ}")


def _error_msg(code: int) -> bytes:
    return bytes([MSG_ERROR, code])


Opener = Callable[[int, File], BinaryIO]


async def send_files(c: E2E, manifest: Sequence[File], open_file: Opener, *, window: int = DEFAULT_WINDOW,
                     on_chunk: Optional[Callable[[int], None]] = None) -> None:
    """Stream every byte the receiver does not have yet and
    return once it reports every file verified. Call again on a new stream
    after a dropped link: the receiver says where each file stands."""
    m = list(manifest)
    typ, first = await _read_message(c, len(m))
    if typ == MSG_ERROR:
        raise _RemoteError(first)
    if typ != MSG_STATE or len(first) != len(m):
        await _quiet_write(c, _error_msg(CODE_PROTOCOL))
        raise _ProtocolError("xfer: protocol violation: expected the receiver's state")
    for i, o in enumerate(first):
        if o > m[i].size:
            await _quiet_write(c, _error_msg(CODE_PROTOCOL))
            raise _ProtocolError("xfer: protocol violation: state past the end of a file")
    acked = list(first)
    sent = list(first)
    start = list(first)
    window = window if window > 0 else DEFAULT_WINDOW
    loop = asyncio.get_running_loop()
    done: "asyncio.Future[None]" = loop.create_future()
    changed = asyncio.Event()
    in_flight = 0

    def finish(err: Optional[BaseException]) -> None:
        if not done.done():
            if err is None:
                done.set_result(None)
            else:
                done.set_exception(err)
        changed.set()

    async def acks() -> None:
        nonlocal in_flight
        try:
            while True:
                typ, val = await _read_message(c, len(m))
                if typ == MSG_ACK:
                    f, off = val
                    if not (f < len(m) and off <= sent[f] and off > acked[f]):
                        raise _ProtocolError("xfer: protocol violation: bad acknowledgement")
                    acked[f] = off
                    if in_flight == 0:
                        raise _ProtocolError("xfer: protocol violation: acknowledgement with nothing in flight")
                    in_flight -= 1
                    changed.set()
                elif typ == MSG_DONE:
                    finish(None)
                    return
                elif typ == MSG_ERROR:
                    raise _RemoteError(val)
                else:
                    raise _ProtocolError(f"xfer: protocol violation: unexpected message {typ}")
        except BaseException as e:  # noqa: BLE001 - handed to the sender
            finish(e)

    reader = asyncio.ensure_future(acks())
    try:
        for i, f in enumerate(m):
            off = start[i]
            if off >= f.size:
                continue
            try:
                fh = open_file(i, f)
            except OSError as e:
                await _quiet_write(c, _error_msg(CODE_LOCAL))
                raise RelayError(f"xfer: open {f.path!r}: {e}") from None
            with fh:
                try:
                    fh.seek(off)
                except OSError as e:
                    await _quiet_write(c, _error_msg(CODE_LOCAL))
                    raise RelayError(f"xfer: seek {f.path!r}: {e}") from None
                while off < f.size:
                    n = min(CHUNK_SIZE, f.size - off)
                    payload = _read_full(fh, n)
                    if len(payload) != n:
                        await _quiet_write(c, _error_msg(CODE_LOCAL))
                        raise RelayError(f"xfer: read {f.path!r}: unexpected EOF "
                                         "(the file changed since the manifest was made?)")
                    while in_flight >= window and not done.done():
                        changed.clear()
                        await changed.wait()
                    if done.done():
                        if done.exception() is None:
                            raise _ProtocolError("xfer: protocol violation: receiver finished early")
                        done.result()
                    in_flight += 1
                    sent[i] = off + n
                    await c.write(struct.pack(">BIQI", MSG_DATA, i, off, n) + payload)
                    if on_chunk is not None:
                        on_chunk(n)
                    off += n
        await done
    finally:
        reader.cancel()
        try:
            await reader
        except BaseException:  # noqa: BLE001 - the reader's error went through done
            pass


def _read_full(fh: BinaryIO, n: int) -> bytes:
    parts, got = [], 0
    while got < n:
        b = fh.read(n - got)
        if not b:
            break
        parts.append(b)
        got += len(b)
    return b"".join(parts)


async def _quiet_write(c: E2E, data: bytes) -> None:
    try:
        await c.write(data)
    except Exception:  # noqa: BLE001 - the stream may already be gone
        pass


# -------------------------------------------------------------- transport --

def _lookup(name: str) -> List[str]:
    if resolver is not None:
        return list(resolver(name))
    seen: List[str] = []
    for info in socket.getaddrinfo(name, None, type=socket.SOCK_STREAM):
        addr = str(info[4][0])
        if addr not in seen:
            seen.append(addr)
    return seen


def _client_tls() -> ssl.SSLContext:
    """TLS 1.3 with the relay ALPN. The relay is authenticated by the pin of
    its key from the signed list (checked before a byte is sent), not by a CA."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    ctx.set_alpn_protocols([ALPN])
    return ctx


async def open_relay(relay: Relay, *, timeout: float = TLS_TIMEOUT_S) -> _Stream:
    """TLS over TCP to a listed relay, pinned by its key from the list. Only a
    Relay from a verified list reaches here; its address comes from its name."""
    loop = asyncio.get_running_loop()
    addrs = await loop.run_in_executor(None, _lookup, relay.name)
    last: BaseException = RelayError("relay transport: no address for relay")
    for a in addrs:
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(a, relay.tls_port, ssl=_client_tls(), server_hostname=relay.name), timeout)
        except (OSError, asyncio.TimeoutError, ssl.SSLError) as e:
            last = e
            continue
        s = _Stream(reader, writer)
        obj = writer.get_extra_info("ssl_object")
        der = obj.getpeercert(binary_form=True) if obj is not None else None
        try:
            ok = isinstance(der, bytes) and hmac.compare_digest(key_pin(der), relay.key_pin)
        except RelayError:
            ok = False
        if not ok:
            s.close()
            raise RelayError("relay transport: relay key does not match the signed relay list")
        if obj.version() != "TLSv1.3" or obj.selected_alpn_protocol() != ALPN:
            s.close()
            raise RelayError("relay transport: the relay did not agree on TLS 1.3 and the relay protocol")
        return s
    raise RelayError(f"relay transport: {relay.name} unreachable over TLS: {last}")


async def join(s: _Stream, raw_ticket: bytes, *, wait: float = JOIN_TIMEOUT_S) -> None:
    """Send the hello and wait for the relay's status (the other side joining)."""
    if not raw_ticket or len(raw_ticket) > TICKET_MAX_ENCODED:
        raise RelayError("relay wire: malformed hello")
    await s.write(b"PGRL" + bytes([WIRE_VERSION, KIND_JOIN]) + struct.pack(">H", len(raw_ticket)) + raw_ticket)
    try:
        status = (await asyncio.wait_for(s.reader.readexactly(1), wait))[0]
    except asyncio.IncompleteReadError:
        raise ConnectionError("relay stream closed") from None
    except asyncio.TimeoutError:
        raise RelayError("relay: no answer from the relay in time") from None
    s.last = time.monotonic()  # the idle timer starts once the other side joined
    if status != 0:
        raise _StatusError(status)


def probe(relay: Relay) -> float:
    """The TCP connect time to a relay's TLS port."""
    addrs = _lookup(relay.name)
    if not addrs:
        raise RelayError(f"resolve {relay.name}: no address")
    start = time.monotonic()
    with socket.create_connection((addrs[0], relay.tls_port), timeout=PROBE_TIMEOUT_S):
        return time.monotonic() - start


def rank(lst: RelayList, probe_fn: Optional[Callable[[Relay], float]] = None) -> List[str]:
    """The relays that answered, fastest first (by name on a tie)."""
    fn = probe_fn if probe_fn is not None else probe
    got: List[Tuple[float, str]] = []
    lock = threading.Lock()

    def one(r: Relay) -> None:
        try:
            rtt = fn(r)
        except Exception:  # noqa: BLE001 - a relay that does not answer is skipped
            return
        with lock:
            got.append((rtt, r.name))
    threads = [threading.Thread(target=one, args=(r,), daemon=True) for r in lst.relays]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if not got:
        raise RelayError("no relay on the list answered")
    return [name for _, name in sorted(got)]


def _run(coro_fn: Callable[[], Awaitable[T]]) -> T:
    """Run a coroutine to completion from synchronous code, in its own thread
    when this thread already runs an event loop (a notebook)."""
    async def main() -> T:
        return await coro_fn()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(main())
    box: Dict[str, Any] = {}

    def target() -> None:
        try:
            box["v"] = asyncio.run(main())
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller
            box["e"] = e
    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join()
    if "e" in box:
        raise box["e"]
    return box["v"]  # type: ignore[no-any-return]


# ------------------------------------------------------------ the sender ---

def _q(part: Any) -> str:
    """One URL path segment, quoted."""
    return urllib.parse.quote(str(part), safe="")


def upload_name(local: str, hexdigest: str) -> str:
    """The artifact name of an uploaded file, as `pgr run --upload` names it:
    its own name made safe and the start of its SHA-256."""
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", os.path.basename(local)).strip("-.") or "file"
    return "upload-" + base + "-" + hexdigest[:UPLOAD_DIGEST_CHARS]


def file_digest(path: str) -> Tuple[str, int]:
    """(SHA-256 hex, size) of a local file."""
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


@dataclass
class _Upload:
    local: str
    job_path: str
    sha256: str
    size: int
    artifact: str

    def input(self) -> Dict[str, Any]:
        entry: Dict[str, Any] = {"artifact": self.artifact, "path": self.job_path}
        if input_path_ok(self.job_path):
            entry["size"] = self.size
            entry["sha256"] = self.sha256
        return entry


def uploads_of(uploads: Union[Mapping[str, str], Iterable[Tuple[str, str]]]) -> List[_Upload]:
    """`run(uploads=)`: {local file: job path} or (local file, job path) pairs.
    Each file is hashed now, and must be a regular file."""
    pairs = list(uploads.items()) if isinstance(uploads, Mapping) else [tuple(p) for p in uploads]
    out = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError("uploads: give {local file: job path} or (local file, job path) pairs")
        local, job_path = str(os.fspath(pair[0])).strip(), str(pair[1]).strip()
        if not local or not job_path:
            raise ValueError(f"uploads: an empty file or job path in {pair!r}")
        if not os.path.isfile(local):
            raise ValueError(f"uploads: {local} is not a regular file")
        digest, size = file_digest(local)
        out.append(_Upload(local, job_path, digest, size, upload_name(local, digest)))
    return out


class Transfer:
    """How one run's uploads reach the host: through the store (uploaded before
    the submit) or a relay (streamed after it). Built by `Client.run`."""

    def __init__(self, transport: str, mode: str, uploads: List[_Upload], project_id: str):
        self.transport = transport
        self.mode = mode
        self.uploads = uploads
        self.project_id = project_id
        self.note = ""
        self.relay = False
        self.ranked: List[str] = []
        self.relays: Optional[RelayList] = None
        self.private = b""
        self.public = b""
        self.manifest: List[File] = []
        self._stored = False
        self._copy: Optional[threading.Thread] = None
        self._copy_started = False
        self._stop_copy: threading.Event = threading.Event()

    @property
    def inputs(self) -> List[Dict[str, Any]]:
        return [u.input() for u in self.uploads]

    # -- before the submit -------------------------------------------------
    def plan(self, client: "Client", stored_inputs: bool) -> None:
        """Decide whether the uploads go through a relay. For
        "auto" every reason not to falls back to the store; "relay" raises."""
        if self.transport == TRANSPORT_STORE:
            return
        try:
            self._plan(client, stored_inputs)
            self.relay = True
        except _Skip as e:
            if self.transport == TRANSPORT_RELAY:
                raise RelayError(f"transport='relay': {e}. Use transport='store' or 'auto'") from None
            self.note = f"Sending files through the store: {e}."
            log.info(self.note)

    def _plan(self, client: "Client", stored_inputs: bool) -> None:
        from .client import PogoroError
        if not available():
            raise _Skip('relayed transfer needs the cryptography package (pip install "pogoro[relay]")')
        if stored_inputs:
            raise _Skip("a relayed job takes all its inputs through the relay, and this one also names "
                        "stored artifacts (inputs=)")
        try:
            resp = client._request("GET", "/relays") or {}
        except PogoroError as e:
            if e.status == 404:
                raise _Skip("this server does not offer relayed transfer") from None
            raise _Skip(f"the relay list could not be fetched ({e.message})") from None
        pinned_text = _env.getenv(ENV_PUBLIC_KEYS)
        pinned = parse_public_keys(pinned_text) if pinned_text else []
        try:
            self.relays = verify_response(resp, pinned)
        except (RelayError, ValueError) as e:
            raise _Skip(f"the relay list did not verify ({e})") from None
        try:
            self.ranked = rank(self.relays)
        except RelayError as e:
            raise _Skip(str(e)) from None
        for u in self.uploads:
            if not input_path_ok(u.job_path):
                raise _Skip(f"the job path {u.job_path} cannot be checked against a manifest")
        try:
            self.manifest = manifest_of(self.inputs)
        except RelayError as e:
            raise _Skip(str(e)) from None
        self.private, self.public = generate_key()

    def attach(self, client: "Client", body: Dict[str, Any]) -> Dict[str, Any]:
        """The submit body for this transfer. Store: the files are uploaded
        first. Relay: the relay fields are set, and a durable store copy's
        artifacts are created (so the claim names them) and uploaded in the
        background while the relay streams."""
        body = dict(body)
        if self.relay:
            mine = self.inputs
            why = ""
            if [i for i in body.get("inputs") or [] if i not in mine]:
                why = ("this job also takes stored artifacts (such as the packages of a GPU job), and a relayed "
                       "job takes all its inputs through the relay")
            elif body.get("splittable"):
                why = "a job that can run as parts takes its inputs from the store"
            if why:
                if self.transport == TRANSPORT_RELAY:
                    raise RelayError(f"transport='relay': {why}. Use transport='store' or 'auto'")
                self.relay = False
                self.note = f"Sending files through the store: {why}."
                log.info(self.note)
        if not self.relay:
            self._upload_all(client)
            body.pop("transport", None)
            body.pop("inputs_mode", None)
            body.pop("relay_client_key", None)
            return body
        if self.mode == INPUTS_DURABLE:
            self._start_store_copy(client)
        body.update(transport=TRANSPORT_RELAY, inputs_mode=self.mode, relay_client_key=encode_key(self.public))
        return body

    def _listed(self, client: "Client") -> List[Dict[str, Any]]:
        """The project's artifacts, read once for every file of the transfer."""
        arts = (client._request("GET", "/artifacts") or {}).get("artifacts") or []
        return [a for a in arts if isinstance(a, dict) and
                str(a.get("project_id", self.project_id)) == str(self.project_id)]

    def _uploaded(self, client: "Client", u: _Upload, listed: Optional[List[Dict[str, Any]]] = None) -> bool:
        for a in listed if listed is not None else self._listed(client):
            if a.get("name") == u.artifact and a.get("version", UPLOAD_VERSION) == UPLOAD_VERSION and \
                    a.get("digest"):
                return True
        return False

    def _upload_all(self, client: "Client") -> None:
        """Each file not uploaded before goes to the store now."""
        if self._stored:
            return
        listed = self._listed(client)  # once for every file
        for u in self.uploads:
            if self._uploaded(client, u, listed):
                log.info("Using %s, already uploaded (as %s)", u.local, u.artifact)
                continue
            client.upload_file(self.project_id, u.artifact, u.local, version=UPLOAD_VERSION)
            log.info("Uploaded %s (as %s)", u.local, u.artifact)
        self._stored = True

    def _start_store_copy(self, client: "Client") -> None:
        if self._copy_started:
            return
        pending = []
        listed = self._listed(client)
        for u in self.uploads:
            if self._uploaded(client, u, listed):
                continue
            pending.append((u, client._create_artifact(self.project_id, u.artifact, UPLOAD_VERSION)))
        self._copy_started = True

        def copy() -> None:
            for u, created in pending:
                if self._stopper().is_set():
                    return
                try:
                    with open(u.local, "rb") as f:
                        client._send_artifact(created, f, u.size, u.sha256)
                except Exception as e:  # noqa: BLE001 - the relay still sends it
                    log.warning("The store copy of %s was not uploaded (%s); the relay still sends it.", u.local, e)
                    return
        self._copy = threading.Thread(target=copy, name="pogoro-store-copy", daemon=True)
        self._copy.start()

    # -- after the submit --------------------------------------------------
    def _stopper(self) -> threading.Event:
        """The event that stops the store copy (made on first use)."""
        ev: Optional[threading.Event] = self.__dict__.get("_stop_copy")
        if ev is None:
            ev = self.__dict__.setdefault("_stop_copy", threading.Event())
        assert ev is not None
        return ev

    def deliver(self, client: "Client", job: "Job", timeout: Optional[float] = None) -> "Job":
        """Stream the inputs to whichever host holds the job (relay), and wait
        for the durable store copy; returns the job marked with the path.

        Delivery is bounded: by `timeout`, else DELIVERY_TIMEOUT_S (6 h; past
        it, durable inputs are left to the store copy), and each relay stream
        by IDLE_TIMEOUT_S with nothing moving either way. When delivery fails
        or is interrupted (KeyboardInterrupt), the job is cancelled at once (it
        would only wait for inputs that never come), the store copy is
        stopped, and the error names the job (`details["job_id"]`)."""
        if not self.relay:
            return dataclasses.replace(job, transfer="store", transfer_note=self.note) if self.uploads else job
        from .client import PogoroError
        deadline = time.monotonic() + (DELIVERY_TIMEOUT_S if timeout is None else timeout)
        try:
            path = _Sender(client, self, deadline).send(job.id)
        except BaseException as e:
            # Cancel first: the job would only wait for inputs that never come.
            # Then stop the store copy (it ends after the file it is on), and
            # wait for it only briefly.
            client._cancel_quietly(job.id)
            self._stopper().set()
            if self._copy is not None:
                self._copy.join(COPY_STOP_WAIT_S)
            if isinstance(e, PogoroError) and "job_id" not in (e.details or {}):
                e.details = dict(e.details or {}, job_id=job.id)
            raise
        if self._copy is not None:
            # Bounded by the client's transfer_timeout: it ends once it stops making progress.
            self._copy.join()
        return dataclasses.replace(job, transfer=path, transfer_note=self.note)


class _Skip(Exception):
    pass


class _Sender:
    """Stream one job's inputs."""

    def __init__(self, client: "Client", t: Transfer, deadline: Optional[float] = None):
        self.client, self.t = client, t
        self.deadline = deadline if deadline is not None else time.monotonic() + DELIVERY_TIMEOUT_S

    def _report(self, job_id: str, path: str, fallback: str) -> None:
        try:
            self.client._request("POST", f"/jobs/{_q(job_id)}/transfer",
                                 {"direction": "input", "path": path, "bytes": 0, "fallback": fallback})
        except Exception:  # noqa: BLE001 - metrics only
            pass

    def send(self, job_id: str) -> str:
        """Nearest relay first, twice each; then the next relay; three rounds
        over every relay; then the durable store copy, or an error (direct).
        Returns the path the inputs took ("relay" or "store")."""
        from .client import PogoroError
        t = self.t
        for _ in range(ROUNDS):
            for name in t.ranked:
                for _ in range(2):
                    reasons: List[str] = []
                    if time.monotonic() >= self.deadline:
                        return self._out_of_time(job_id)
                    try:
                        sent = self._send_via(job_id, name, reasons)
                    except _InputsDone:
                        return TRANSPORT_RELAY
                    except PogoroError as e:
                        if e.code != "relay_timeout":
                            log.info("Relay %s: %s; trying again.", name, e)
                            continue
                        return self._out_of_time(job_id)
                    except _DigestMismatch as e:
                        raise PogoroError(0, "input_digest_mismatch",
                                          f"a file changed while it was sent ({e}); submit the job again",
                                          {"job_id": job_id}) from None
                    except (RelayError, OSError, asyncio.TimeoutError, PogoroError) as e:
                        log.info("Relay %s: %s; trying again.", name, e)
                        continue
                    finally:
                        for r in reasons:
                            self._report(job_id, TRANSPORT_RELAY, r)
                    log.info("Sent %d input bytes through relay %s.", sent, name)
                    return TRANSPORT_RELAY
                self._report(job_id, TRANSPORT_RELAY, REASON_RELAY_UNAVAILABLE)
        if t.mode == INPUTS_DURABLE:
            self._report(job_id, TRANSPORT_STORE, REASON_STORE)
            log.info("No relay could carry the inputs; the host takes the store copy.")
            return TRANSPORT_STORE
        raise PogoroError(0, "inputs_unavailable",
                          "no relay could carry the inputs, and with inputs_mode='direct' there is no store copy: "
                          "the job fails with inputs_unavailable. Submit it again, or use inputs_mode='durable'",
                          {"job_id": job_id})

    def _out_of_time(self, job_id: str) -> str:
        """The delivery deadline passed: durable inputs are left to the store
        copy (the job stays queued); direct ones cannot arrive."""
        from .client import PogoroError
        if self.t.mode == INPUTS_DURABLE:
            self._report(job_id, TRANSPORT_STORE, REASON_STORE)
            log.info("No host took the inputs through a relay in time; the host takes the store copy.")
            return TRANSPORT_STORE
        raise PogoroError(0, "relay_timeout", f"no host took the inputs of job {job_id} in time "
                          "(inputs_mode='direct' has no store copy)", {"job_id": job_id})

    def _ticket(self, job_id: str, name: str) -> Dict[str, Any]:
        from .client import PogoroError
        while True:
            if time.monotonic() >= self.deadline:
                raise PogoroError(0, "relay_timeout", f"no host took the inputs of job {job_id} in time",
                                  {"job_id": job_id})
            try:
                resp = self.client._exchange("POST", f"/jobs/{_q(job_id)}/relay-ticket",
                                             {"relay": name, "direction": "input", "wait_s": TICKET_WAIT_S},
                                             timeout=max(self.client.timeout, TICKET_HTTP_TIMEOUT_S))[0]
            except PogoroError as e:
                if e.status == 409:
                    raise _InputsDone() from None
                raise
            if resp:
                return dict(resp)
            # 204: no host holds the job in receiving; still queued, or past it.
            job = self.client._request("GET", f"/jobs/{_q(job_id)}") or {}
            if str(job.get("status") or "") not in AWAITING_INPUTS:
                raise _InputsDone()

    def _send_via(self, job_id: str, name: str, reasons: List[str]) -> int:
        """Wait for a host to hold the job, then join it through relay `name`
        and send whatever the host does not have yet."""
        t = self.t
        assert t.relays is not None
        resp = self._ticket(job_id, name)
        raw = ticket_from_string(str(resp.get("ticket") or ""))
        peer = decode_key(str(resp.get("peer_key") or ""))
        attempt = int(resp.get("attempt") or 0)
        tk = parse_ticket(raw)
        jid = uuid.UUID(job_id)
        if tk.role != ROLE_CLIENT or tk.job_id != jid or tk.client_key != t.public or tk.host_key != peer or \
                tk.attempt != attempt:
            raise RelayError("the coordinator's ticket does not match this job")
        relay = t.relays.relay(tk.relay)  # the dial guard: listed names only
        sent = 0

        def counted(n: int) -> None:
            nonlocal sent
            sent += n

        def opener(i: int, f: File) -> BinaryIO:
            return open(t.uploads[i].local, "rb")

        async def go() -> None:
            try:
                s = await open_relay(relay)
            except RelayError:
                reasons.append(REASON_RELAY_UNAVAILABLE)
                raise
            try:
                try:
                    await join(s, raw)
                except _StatusError as e:
                    reasons.append(REASON_PEER_TIMEOUT if e.status == STATUS_PEER_TIMEOUT else REASON_REFUSED)
                    raise
                c = await E2E.handshake(s, t.private, t.public, peer, jid, attempt)
                try:
                    await send_files(c, t.manifest, opener, on_chunk=counted)
                except _RemoteError as e:
                    if e.code == CODE_DIGEST_MISMATCH:
                        raise _DigestMismatch(str(e)) from None
                    raise
            finally:
                s.close()
        _run(go)
        return sent
