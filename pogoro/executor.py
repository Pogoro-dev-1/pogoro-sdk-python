"""`pogoro.Executor`: a `concurrent.futures.Executor` that runs each call as a job.

    with pogoro.Executor(parallel=8, packages="auto") as ex:
        futures = [ex.submit(score, path) for path in paths]
        for f in concurrent.futures.as_completed(futures):
            print(f.result())

        print(list(ex.map(square, range(10))))

Code written for `ProcessPoolExecutor` works unchanged. Each call is a remote
function call (see `pogoro.remote`): the function and its arguments are
shipped as source or with cloudpickle, and the value comes back as JSON
unless you pass `result="pickle", trust_hosts=True`.

Cancelling a future cancels its job. `shutdown(cancel_futures=True)`, and
leaving a `with` block on an exception, cancel the jobs that are still
running as well as those not started.
"""

from __future__ import annotations

import concurrent.futures
import inspect
import threading
import time
from typing import Any, Callable, Dict, Optional, Set, Tuple

from .client import Client, WaitTimeout
from . import remote as _remote

# pogoro.function's defaults, to tell a decorator's own settings from them.
_DEFAULTS = {name: p.default for name, p in inspect.signature(_remote.remote).parameters.items()
             if p.default is not inspect.Parameter.empty}

__all__ = ["Executor", "JobFuture"]


class JobFuture(concurrent.futures.Future):  # type: ignore[type-arg]
    """A Future for one call. `job_id` is the job's id once it was submitted
    (None before). `cancel()` cancels the job as well, even once it runs."""

    def __init__(self) -> None:
        super().__init__()
        self.job_id: Optional[str] = None
        self._call: Any = None
        self._stop = threading.Event()
        self._guard = threading.Lock()
        self._started = False

    def cancel(self) -> bool:
        with self._guard:
            # The future stays pending while its job runs, so it can be cancelled.
            if not super().cancel():
                return False
            self.set_running_or_notify_cancel()  # wakes wait() and as_completed()
        self._stop.set()
        call = self._call
        if call is not None:
            call.abort()
        return True

    def running(self) -> bool:
        """True while the call's job is being submitted or runs."""
        return self._started and not self.done()

    def _set(self, value: Any = None, error: Optional[BaseException] = None) -> None:
        with self._guard:
            if self.cancelled():
                return
            self.set_running_or_notify_cancel()
        if error is not None:
            self.set_exception(error)
        else:
            self.set_result(value)


class Executor(concurrent.futures.Executor):
    """Run calls as Pogoro jobs, `parallel` at a time.

    `client` is the Client to use (the default one when left out).
    `run_options` are `pogoro.function`'s options and apply to every call:
    `cpu`, `ram_mb`, `packages` (`"auto"` installs what the calls use),
    `gpu_enabled`, `timeout` (per call, default 600 seconds), `result`,
    `trust_hosts`, ... A function decorated with `@pogoro.function` keeps its
    own options over these. `max_workers` is accepted as another name for
    `parallel`, as in `ProcessPoolExecutor`."""

    def __init__(self, client: Optional[Client] = None, parallel: int = 4, *,
                 max_workers: Optional[int] = None, **run_options: Any):
        if max_workers is not None:
            parallel = max_workers
        if parallel < 1:
            raise ValueError("parallel must be at least 1")
        self.parallel = parallel
        self.options: Dict[str, Any] = dict(run_options)
        if client is not None:
            self.options["client"] = client
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="pogoro")
        self._lock = threading.Lock()
        self._futures: Set[JobFuture] = set()
        self._closed = False

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> JobFuture:
        """Run `fn(*args, **kwargs)` as a job; the future holds its value."""
        opts = dict(self.options)
        if isinstance(fn, _remote.RemoteFunction):
            # The decorator's own settings win; the ones it left at their default do not.
            opts.update({k: v for k, v in fn.options.items() if v is not None and v != _DEFAULTS.get(k)})
            fn = fn.__wrapped__
        future = JobFuture()
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self._futures.add(future)
        future.add_done_callback(self._forget)
        self._pool.submit(self._work, future, fn, args, kwargs, opts)
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Take no more calls. `cancel_futures=True` cancels every call not yet
        finished, including the jobs that are running. `wait=True` waits for
        the rest to finish."""
        with self._lock:
            self._closed = True
            futures = list(self._futures)
        if cancel_futures:
            for f in futures:
                f.cancel()
        self._pool.shutdown(wait=wait)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # On an error (Ctrl-C included) stop paying for jobs nobody will read.
        self.shutdown(wait=True, cancel_futures=exc_type is not None)

    def _forget(self, future: Any) -> None:
        with self._lock:
            self._futures.discard(future)

    def _work(self, future: JobFuture, fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any],
              opts: Dict[str, Any]) -> None:
        if future.cancelled():
            return
        future._started = True
        call = None
        try:
            client, project_id = _remote._resolve(opts)
            call = _remote._Call(client, project_id, fn, args, kwargs, opts)
            if future.cancelled():
                return
            future._call = call
            future.job_id = call.start()
            if future.cancelled():
                call.abort()  # cancelled while it was being submitted
                return
            job = _wait(client, future, call)
            if job is None:
                return  # cancelled; cancel() stopped the job
            future._set(call.finish(job))
        except BaseException as e:  # noqa: BLE001 - goes to the future
            if call is not None and call.job_id:
                call.abort()  # stop a job nobody waits for; one that ended is left as it is
            future._set(error=e)
        finally:
            if call is not None:
                call.cleanup()


def _wait(client: Client, future: JobFuture, call: Any) -> Any:
    """Poll the job until it ends; None when the future was cancelled first."""
    deadline = time.monotonic() + call.timeout
    poll = 1.0
    while not future._stop.is_set():
        job = client.get(call.job_id)
        if job.done:
            return job
        left = deadline - time.monotonic()
        if left <= 0:
            call.abort()
            raise WaitTimeout(call.job_id, job.status)
        future._stop.wait(min(poll, left))
        poll = min(poll * 1.5, 10.0)
    return None
