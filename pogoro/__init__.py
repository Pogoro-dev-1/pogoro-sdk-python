"""Pogoro Python SDK.

    import pogoro

    r = pogoro.invoke("python -c 'print(6*7)'")   # runs, waits, returns output
    print(r.output, r.cost_usd)

    @pogoro.function(gpu_enabled=True)   # a GPU when one fits, else CPUs
    def train(epochs):
        import torch
        ...

The module-level helpers use a Client that finds its server and API key on
its own (PGR_API_KEY, or the CLI's saved sign-in); build your own Client for
anything else.
"""

import threading as _threading
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence, Union

from . import _env
from .client import (
    PRODUCTION_COORDINATOR,
    BudgetExceeded,
    DEFAULT_KEY_SCOPES,
    Client,
    IdempotencyKeyReused,
    JobFailed,
    KeyLimitExceeded,
    PogoroError,
    WaitTimeout,
    resolve_login,
)
from .auto import AutoPlan, Estimate
from .models import Job, JobPart, LogChunk, LogPage, Result, format_usd
from .parts import my_share, part
from .runtimes import RUNTIMES, Runtime, runtime_ids
from .executor import Executor, JobFuture

# DEFAULT_COORDINATOR is PGR_SERVER (the same setting the CLI
# reads), else production. It is read once, at import. Pass your own URL to
# Client to use another coordinator, such as a test server of your own.
DEFAULT_COORDINATOR = _env.getenv("SERVER") or PRODUCTION_COORDINATOR

_default_lock = _threading.Lock()
_default_client = None


def default_client() -> Client:
    """The shared Client the module-level helpers use, created on first use."""
    global _default_client
    with _default_lock:
        if _default_client is None:
            _default_client = Client()
        return _default_client


def set_default_client(client: Optional[Client]) -> None:
    """Use `client` for the module-level helpers (None: find one again on next use)."""
    global _default_client
    with _default_lock:
        _default_client = client


def run(command: Union[str, Sequence[str]], **options: Any) -> Job:
    """`Client.run` on the default client: submit and return the job."""
    return default_client().run(command, **options)


def invoke(command: Union[str, Sequence[str]], **options: Any) -> Result:
    """`Client.invoke` on the default client: run, wait, return the output."""
    return default_client().invoke(command, **options)


def run_many(commands: Iterable[Any], **options: Any) -> List[Any]:
    """`Client.run_many` on the default client: run many jobs, `parallel` at a time."""
    return default_client().run_many(commands, **options)


def run_each(commands: Iterable[Any], **options: Any) -> Iterator[Any]:
    """`Client.run_each` on the default client: yield each Result as its job ends."""
    return default_client().run_each(commands, **options)


def function(fn: Optional[Callable[..., Any]] = None, **options: Any) -> Any:
    """`pogoro.remote.remote`: run a Python function as a job when it is called."""
    from .remote import remote
    return remote(fn, **options)


def load_ipython_extension(ipython: Any) -> None:
    """`%load_ext pogoro`: the %%pogoro and %pogoro_status magics (see pogoro.notebook)."""
    from .notebook import load_ipython_extension as load
    load(ipython)


__all__ = [
    "Client",
    "PogoroError",
    "WaitTimeout",
    "Job",
    "LogChunk",
    "LogPage",
    "JobFailed",
    "BudgetExceeded",
    "KeyLimitExceeded",
    "IdempotencyKeyReused",
    "JobPart",
    "part",
    "my_share",
    "DEFAULT_KEY_SCOPES",
    "Result",
    "Runtime",
    "AutoPlan",
    "Estimate",
    "RUNTIMES",
    "runtime_ids",
    "format_usd",
    "resolve_login",
    "default_client",
    "set_default_client",
    "run",
    "invoke",
    "run_many",
    "run_each",
    "function",
    "Executor",
    "JobFuture",
    "DEFAULT_COORDINATOR",
    "PRODUCTION_COORDINATOR",
]
from ._version import __version__  # noqa: E402
