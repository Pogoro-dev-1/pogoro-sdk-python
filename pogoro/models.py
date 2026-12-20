"""Customer-facing models. They mirror the API's `Job` and `LogsResponse` objects.

There is deliberately no node, host, provider, or IP field: customer surfaces never
expose node identity. Unknown keys in a server response are dropped, so a field
added to the wire format cannot leak into these models by accident.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# These are the terminal states exposed by the customer API.  In particular,
# lost and preempted are terminal too: callers must not poll forever when a node
# disappears or the scheduler reclaims a job.
TERMINAL_STATUSES = frozenset({
    "succeeded", "failed", "cancelled", "lost", "preempted",
})


def _pick(cls: type, data: Dict[str, Any]) -> Dict[str, Any]:
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in data.items() if k in names}


@dataclass(frozen=True)
class Job:
    id: str
    status: str
    image: str
    # class is a Python keyword; the wire name is "class".
    job_class: str = ""
    image_digest: Optional[str] = None
    cpu: int = 0
    ram_mb: int = 0
    arch: Optional[str] = None
    region: Optional[str] = None
    network: str = "none"
    timeout_s: int = 0
    priority: str = "normal"
    trust: str = ""
    attempt: int = 0
    emulated: bool = False
    exit_code: Optional[int] = None
    failure_reason: Optional[str] = None
    estimated_cost_micros: int = 0
    running_cost_micros: int = 0
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    # Ids of the jobs this one waits on (status "waiting" until they all succeed).
    after: List[str] = field(default_factory=list)
    # Set by the SDK, not the coordinator: why a gpu_enabled job runs on
    # CPUs through the CUDA fallback instead of a GPU ("" when it did not fall back).
    fallback: str = ""
    # Set by the SDK: the job that installs this GPU job's packages, which this
    # one waits for ("" when there is none).
    setup_job: str = ""
    # Set by the SDK: True when the coordinator answered a repeated idempotency
    # key with the job it had already made (no new job was started).
    replayed: bool = False
    # Set by the SDK for a run with uploads=: how the files reached the host
    # ("relay" or "store"), and why a transport="auto" run used the store.
    transfer: str = ""
    transfer_note: str = ""
    # Split jobs: whether the job can run as parts (Pogoro decides, and splits
    # only when no single machine can run it), and once planned, its parts in
    # index order.
    splittable: bool = False
    max_parts: Optional[int] = None
    min_part_ram_mb: Optional[int] = None
    split_note: str = ""
    parts: List["JobPart"] = field(default_factory=list)

    @classmethod
    def from_api(cls, data: Dict[str, Any]) -> "Job":
        d = dict(data)
        d.pop("replayed", None)
        if "after" in d:
            d["after"] = [str(x) for x in d.get("after") or []]
        if "parts" in d:
            d["parts"] = [JobPart.from_api(p) for p in d.get("parts") or [] if isinstance(p, dict)]
        if "class" in d:
            d["job_class"] = d.pop("class")
        return cls(**_pick(cls, d))

    @property
    def done(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def succeeded(self) -> bool:
        return self.status == "succeeded"

    @property
    def cost_micros(self) -> int:
        """What the job has cost so far, in USD micros (1,000,000 = $1).

        The coordinator's running figure, which stops when the job ends (as
        `pgr run` and the desktop app show it). `estimated_cost_micros` is not
        used: until the host reports usage, and for a job that never ran, it is
        the job's maximum cost, not what it cost."""
        return max(self.running_cost_micros, 0)

    @property
    def cost_usd(self) -> float:
        """`cost_micros` in US dollars, for display. Sum micros, not floats, for totals."""
        return self.cost_micros / 1_000_000

    def _repr_html_(self) -> str:
        from .notebook import job_html
        return job_html(self)


@dataclass(frozen=True)
class JobPart:
    """One part of a job that runs as parts: its index (from 0), status, size,
    exit code and times."""
    index: int
    status: str = ""
    cpu: int = 0
    ram_mb: int = 0
    exit_code: Optional[int] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None

    @classmethod
    def from_api(cls, data: Dict[str, Any]) -> "JobPart":
        return cls(**_pick(cls, data))


@dataclass(frozen=True)
class LogChunk:
    seq: int
    text: str


@dataclass(frozen=True)
class LogPage:
    chunks: List[LogChunk] = field(default_factory=list)
    next_seq: int = 0
    status: str = ""

    @classmethod
    def from_api(cls, data: Dict[str, Any]) -> "LogPage":
        chunks = [LogChunk(seq=int(c.get("seq", 0)), text=str(c.get("text", ""))) for c in data.get("chunks") or []]
        return cls(chunks=chunks, next_seq=int(data.get("next_seq", 0)), status=str(data.get("status", "")))


def format_usd(micros: int) -> str:
    """$0.0123 style: four decimals below a dollar, two above."""
    usd = micros / 1_000_000
    return f"${usd:,.4f}" if abs(usd) < 1 else f"${usd:,.2f}"


@dataclass(frozen=True)
class Result:
    """A finished job with its output, as `Client.invoke` returns it."""
    job: Job
    output: str = ""
    # True when the log was longer than `max_output_bytes` and only its end is kept.
    truncated: bool = False
    # Set by run_many and run_each: the item's place in the commands given.
    index: Optional[int] = None

    @property
    def ok(self) -> bool:
        return self.job.succeeded

    @property
    def exit_code(self) -> Optional[int]:
        return self.job.exit_code

    @property
    def cost_micros(self) -> int:
        return self.job.cost_micros

    @property
    def cost_usd(self) -> float:
        return self.job.cost_usd

    def _repr_html_(self) -> str:
        from .notebook import result_html
        return result_html(self)

    def raise_for_status(self) -> "Result":
        """Raise JobFailed unless the job succeeded; return self so calls chain."""
        if not self.ok:
            from .client import JobFailed
            raise JobFailed(self)
        return self
