"""A joblib backend that runs each batch of tasks as a Pogoro job.

    import joblib, pogoro.joblib

    pogoro.joblib.register(trust_hosts=True)
    with joblib.parallel_config(backend="pogoro", n_jobs=8):
        results = joblib.Parallel()(joblib.delayed(f)(x) for x in xs)
        GridSearchCV(model, grid, n_jobs=8).fit(X, y)     # scikit-learn too

Each batch of tasks is shipped with cloudpickle and runs as one job; up to
`n_jobs` jobs run at once (`n_jobs=-1` means 16; `n_jobs=1` runs here, as
joblib always does). Since every job takes a while to start, the tasks are
split into one batch per worker; pass `batch_size=` to `Parallel` for smaller
batches (more jobs, each with that many tasks).

The values come back pickled, which lets the host that runs the job run code
on this machine, so the backend needs `trust_hosts=True`, given to `register`
or to `parallel_config`. Every other keyword is a `pogoro.function` option
(`cpu`, `ram_mb`, `gpu_enabled`, `timeout`, ...). `packages` is `"auto"`
unless you set it: the job installs the packages the tasks use, at the
versions installed here.

joblib and cloudpickle are needed here (`pip install joblib cloudpickle`);
this module imports them only when used.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

__all__ = ["register", "NAME", "ALL_JOBS"]

NAME = "pogoro"
# The number of jobs at once that n_jobs=-1 (all) means.
ALL_JOBS = 16
_backend_class: Optional[type] = None


def register(name: str = NAME, **options: Any) -> None:
    """Register the backend with joblib as `name` ("pogoro"). `options` are
    the defaults for every job it runs; `parallel_config(backend="pogoro",
    ...)` can add to them."""
    _joblib()
    import joblib

    cls = backend_class()

    def factory(**params: Any) -> Any:
        return cls(**{**options, **params})
    joblib.register_parallel_backend(name, factory)


def _joblib() -> None:
    try:
        import joblib  # noqa: F401
    except ImportError:
        raise ImportError("the pogoro joblib backend needs joblib: pip install joblib") from None


def backend_class() -> type:
    """The backend class (built on joblib's ParallelBackendBase when first asked for)."""
    global _backend_class
    if _backend_class is not None:
        return _backend_class
    _joblib()
    try:
        from joblib.parallel import ParallelBackendBase
    except ImportError:  # older joblib keeps it here only
        from joblib._parallel_backends import ParallelBackendBase
    from .executor import Executor
    from .remote import RemoteError

    class PogoroBackend(ParallelBackendBase):  # type: ignore[misc]
        """Each batch of tasks runs as one Pogoro job, through `pogoro.Executor`."""

        default_n_jobs = 4
        supports_retrieve_callback = True
        supports_timeout = True
        supports_sharedmem = False
        uses_threads = False

        def __init__(self, nesting_level: Optional[int] = None, inner_max_num_threads: Optional[int] = None,
                     client: Any = None, **run_options: Any):
            super().__init__(nesting_level=nesting_level, inner_max_num_threads=inner_max_num_threads)
            self.client = client
            self.run_options = dict(run_options)
            self.run_options.setdefault("packages", "auto")
            self.run_options.setdefault("result", "pickle")
            self.run_options.setdefault("serializer", "cloudpickle")
            self._executor: Optional[Executor] = None
            self._pre_dispatch: Optional[str] = None
            self.parallel: Any = None

        def effective_n_jobs(self, n_jobs: Optional[int]) -> int:
            if n_jobs == 0:
                raise ValueError("n_jobs == 0 in Parallel has no meaning")
            if n_jobs is None:
                return self.default_n_jobs
            if n_jobs < 0:
                return max(1, ALL_JOBS + 1 + n_jobs)
            return int(n_jobs)

        def configure(self, n_jobs: Optional[int] = 1, parallel: Any = None, prefer: Optional[str] = None,
                      require: Optional[str] = None, **_: Any) -> int:
            if self.run_options.get("result") == "pickle" and not self.run_options.get("trust_hosts"):
                raise RemoteError("pickle_requires_trust_hosts",
                                  "the pogoro joblib backend returns pickled values, which lets the host run "
                                  "code on this machine; pass trust_hosts=True to pogoro.joblib.register() or "
                                  "to parallel_config() only if you trust every host")
            n = self.effective_n_jobs(n_jobs)
            self.parallel = parallel
            # Every job costs a start-up, so cut the input into one batch per
            # worker (or batches of Parallel's batch_size) instead of joblib's
            # small batches at the end of the input. That needs the whole input
            # at once; a pre_dispatch the caller set is kept.
            if parallel is not None and str(getattr(parallel, "pre_dispatch", "")).replace(" ", "") == "2*n_jobs":
                self._pre_dispatch = parallel.pre_dispatch
                parallel.pre_dispatch = "all"
            self._executor = Executor(self.client, parallel=n, **self.run_options)
            return n

        def compute_batch_size(self) -> int:
            # Parallel takes up to n_jobs * this many tasks and splits them
            # evenly between the workers: with the whole input, one batch each.
            return 1_000_000

        def submit(self, func: Callable[[], Any], callback: Optional[Callable[[Any], Any]] = None) -> Any:
            if self._executor is None:
                raise RuntimeError("the pogoro backend is not configured")
            future = self._executor.submit(func)
            if callback is not None:
                future.add_done_callback(callback)
            return future

        def apply_async(self, func: Callable[[], Any], callback: Optional[Callable[[Any], Any]] = None) -> Any:
            return self.submit(func, callback)  # joblib before 1.5 calls this instead of submit

        def retrieve_result_callback(self, out: Any) -> Any:
            return out.result()

        def retrieve_result(self, out: Any, timeout: Optional[float] = None) -> Any:
            return out.result(timeout=timeout)

        def terminate(self) -> None:
            if self._pre_dispatch is not None and self.parallel is not None:
                self.parallel.pre_dispatch = self._pre_dispatch
                self._pre_dispatch = None
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None

        def abort_everything(self, ensure_ready: bool = True) -> None:
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
                self._executor = None
            if ensure_ready and self.parallel is not None:
                self.configure(n_jobs=self.parallel.n_jobs, parallel=self.parallel)

    _backend_class = PogoroBackend
    return PogoroBackend
