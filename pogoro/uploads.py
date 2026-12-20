"""Job inputs with their manifest entry, and artifact uploads in parts.

Input manifest: a job input may
carry the file's `size` in bytes and `sha256` (64 lower-case hex characters, no
prefix), together or not at all. When the coordinator checks
manifests, the host checks the bytes it receives against them before the job's
process starts and fails the attempt `input_digest_mismatch` (never billed)
when they differ; with it off they are ignored. `job_input` adds them only for
a path the manifest rules accept, so the server never refuses the job for them.

Uploads in parts: when the create-artifact
answer advertises `multipart_above_bytes` and the file is larger, the bytes go
in parts through POST /v1/artifacts/{id}/multipart: start, then for each part
sign a URL bound to its length and SHA-256 and PUT it with exactly the returned
headers, then complete with every part's checksum and ETag. One part is held in
memory at a time; a failed part PUT is tried twice more with fresh URLs; any
failure aborts the upload. Presigned URLs never appear in an error.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Any, BinaryIO, Callable, Dict, List, Mapping, Optional

__all__ = ["job_input", "input_path_ok", "multipart_wanted", "upload_parts", "FAILURE_INPUT_DIGEST_MISMATCH",
           "FAILURE_EGRESS_GATEWAY_PREFIX", "MULTIPART_PART_BYTES", "MULTIPART_MAX_PARTS_PER_REQUEST"]

# Failure reasons of a job (Job.failure_reason) added on 2026-12-18. The first
# is the whole reason; the second is a prefix followed by detail.
FAILURE_INPUT_DIGEST_MISMATCH = "input_digest_mismatch"
FAILURE_EGRESS_GATEWAY_PREFIX = "egress_gateway_unavailable:"

# The path rules of a manifest entry, as the coordinator applies them.
WORK_DIR = "/work"
MAX_PATH_BYTES = 1000

# Coordinator limits: every part but the last is this size at
# most, and one parts action signs at most this many URLs.
MULTIPART_PART_BYTES = 64 << 20
MULTIPART_MAX_PARTS_PER_REQUEST = 100
# How many times one part PUT is tried, each with a freshly signed URL.
PART_PUT_ATTEMPTS = 3


def input_path_ok(path: str) -> bool:
    """Whether the coordinator's manifest rules accept `path`: relative to /work
    or under /work/, not empty, at most 1000 bytes, no "." or ".." segment,
    no doubled or trailing slash, no backslash and no control character."""
    rel = path[len(WORK_DIR) + 1:] if path.startswith(WORK_DIR + "/") else path
    if not rel or len(rel.encode("utf-8", "surrogatepass")) > MAX_PATH_BYTES:
        return False
    if rel.startswith("/") or rel.endswith("/") or "//" in rel or "\\" in rel:
        return False
    if any(seg in (".", "..") for seg in rel.split("/")):
        return False
    return not any(ord(c) < 0x20 or ord(c) == 0x7F for c in rel)


def job_input(artifact: str, path: str, data: Optional[bytes] = None, *, size: Optional[int] = None,
              sha256: Optional[str] = None) -> Dict[str, Any]:
    """A job's `inputs[]` entry. Give the bytes you uploaded as `data` (or their
    `size` and hex `sha256`) and the entry carries the manifest fields, so the
    host checks what it receives; they are left out when the path breaks the
    manifest rules, as the CLI does.

        client.upload_artifact(project, "data-v1", blob)
        client.run("python fit.py", project_id=project,
                   inputs=[job_input("data-v1", "/work/in/data.bin", blob)])
    """
    entry: Dict[str, Any] = {"artifact": artifact, "path": path}
    if data is not None:
        size, sha256 = len(data), hashlib.sha256(data).hexdigest()
    if size is None and sha256 is None:
        return entry
    if size is None or sha256 is None:
        raise ValueError("job_input: give size and sha256 together")
    digest = sha256[len("sha256:"):] if sha256.startswith("sha256:") else sha256
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
        raise ValueError("job_input: sha256 must be 64 hex characters")
    if size < 0:
        raise ValueError("job_input: size must not be negative")
    if input_path_ok(path):
        entry["size"] = int(size)
        entry["sha256"] = digest.lower()
    return entry


def multipart_wanted(above: Any, size: int) -> bool:
    """Whether a file of `size` bytes goes in parts: the coordinator advertised
    a threshold and the file is larger."""
    try:
        limit = int(above or 0)
    except (TypeError, ValueError):
        return False
    return limit > 0 and size > limit


class UploadError(Exception):
    """A multipart upload failed. Its message never holds a presigned URL."""


# sign(body) sends one action to POST /v1/artifacts/{id}/multipart and returns the answer.
Signer = Callable[[Dict[str, Any]], Dict[str, Any]]
# put(url, headers, part) PUTs one part and returns the ETag it answered; it
# raises on failure without the URL in its message.
PartPutter = Callable[[str, Mapping[str, str], bytes], str]


def upload_parts(sign: Signer, put: PartPutter, body: BinaryIO, size: int) -> None:
    """Send exactly `size` bytes of `body` in parts (see the module docstring).
    On any failure the upload is aborted and the error raised."""
    if size <= 0:
        raise UploadError(f"multipart upload: size must be above 0, got {size}")
    start = sign({"action": "start", "size_bytes": size})
    upload_id = str(start.get("upload_id") or "")
    part_size = int(start.get("part_size") or 0)
    count = int(start.get("part_count") or 0)
    if not upload_id or part_size <= 0 or part_size > MULTIPART_PART_BYTES or count <= 0 or \
            count != (size + part_size - 1) // part_size:
        raise UploadError("multipart start: the server's part plan does not fit the file")
    try:
        done: List[Dict[str, Any]] = []
        for n in range(1, count + 1):
            ln = min(part_size, size - (n - 1) * part_size)
            part = _read_exactly(body, ln, n)
            digest = base64.b64encode(hashlib.sha256(part).digest()).decode("ascii")
            etag = _put_part(sign, put, size, upload_id, n, digest, part)
            del part
            done.append({"number": n, "sha256": digest, "etag": etag})
        # The file must end where the declared size says.
        if body.read(1):
            raise UploadError("multipart upload: the file is larger than its declared size")
        sign({"action": "complete", "size_bytes": size, "upload_id": upload_id, "parts": done})
    except BaseException:
        try:
            sign({"action": "abort", "size_bytes": size, "upload_id": upload_id})
        except Exception:  # noqa: BLE001 - the first error is the one to report
            pass
        raise


def _read_exactly(body: BinaryIO, n: int, number: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        b = body.read(n - got)
        if not b:
            raise UploadError(f"multipart part {number}: the file is shorter than its declared size")
        chunks.append(b)
        got += len(b)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _put_part(sign: Signer, put: PartPutter, size: int, upload_id: str, n: int, digest: str, part: bytes) -> str:
    """Sign and PUT one part, retrying a failed PUT with a fresh URL."""
    last: Optional[BaseException] = None
    for _ in range(PART_PUT_ATTEMPTS):
        signed = sign({"action": "parts", "size_bytes": size, "upload_id": upload_id,
                       "parts": [{"number": n, "sha256": digest}]})
        parts = signed.get("parts") or []
        if len(parts) != 1 or int(parts[0].get("number") or 0) != n or not parts[0].get("url"):
            raise UploadError(f"multipart part {n}: the server signed no URL for it")
        headers = {str(k): str(v) for k, v in (parts[0].get("headers") or {}).items()}
        for k, v in headers.items():
            if k.lower() == "content-length" and v.strip() != str(len(part)):
                raise UploadError(f"multipart part {n}: the server signed a different length")
        try:
            return put(str(parts[0]["url"]), headers, part)
        except UploadError as e:
            last = e
    raise UploadError(f"multipart part {n}: {last}")
