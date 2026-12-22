"""Async variant. It runs the synchronous client in worker threads, so behaviour
(retries, error types, models) is identical and there is no second HTTP stack.

AsyncClient has every public method of Client as a coroutine; `wait`, `follow`,
`invoke` and `logs` poll with asyncio.sleep, and `run_each` is an async
generator. Cancelling a task in `follow` or `invoke` cancels the job."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .client import _NO_PICKLE, BudgetExceeded, Client, PogoroError, WaitTimeout, _q, _model, _seconds, _Tail, _transient
from .models import Job, LogChunk, LogPage, Result


class AsyncClient:
    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None, **kwargs: Any):
        self._c = Client(base_url, token, **kwargs)

    @property
    def base_url(self) -> str:
        return self._c.base_url

    def __repr__(self) -> str:
        return f"AsyncClient({self._c.base_url!r})"

    def __reduce__(self) -> Any:
        raise TypeError(_NO_PICKLE)

    async def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(getattr(self._c, name), *args, **kwargs)

    async def run(self, command: Any, legacy_command: Optional[Sequence[str]] = None, **options: Any) -> Job:
        """`Client.run`; the old form `run(image, command)` still works. The
        submit's idempotency key (`idempotency_key=` or a random one) is kept
        across its retries, as in `Client.run`."""
        return await asyncio.to_thread(self._c.run, command, legacy_command, **options)

    async def invoke(self, command: Any, *, timeout: float = 600.0, max_cost_usd: Optional[float] = None,
                     max_output_bytes: int = 1 << 20, on_log: Optional[Callable[[str], Any]] = None,
                     **run_options: Any) -> Result:
        """`Client.invoke` without blocking the event loop. Cancelling the task cancels the job."""
        # The submit runs in a thread that a cancel cannot stop: shield it, and
        # when the task is cancelled meanwhile, cancel the job it made.
        submit = asyncio.ensure_future(self.run(command, **run_options))
        try:
            job = await asyncio.shield(submit)
        except asyncio.CancelledError:
            try:
                made = await submit
            except BaseException:  # noqa: BLE001 - the submit failed: no job to cancel
                raise asyncio.CancelledError() from None
            await asyncio.shield(asyncio.to_thread(self._c._cancel_quietly, made.id))
            raise
        result = await self.follow(job.id, timeout=timeout, max_cost_usd=max_cost_usd,
                                   max_output_bytes=max_output_bytes, on_log=on_log)
        return await asyncio.to_thread(self._c._setup_output, job, result)

    async def follow(self, job_id: str, *, timeout: float = 600.0, max_cost_usd: Optional[float] = None,
                     max_output_bytes: int = 1 << 20, on_log: Optional[Callable[[str], Any]] = None,
                     cancel_on_exit: bool = True) -> Result:
        """`Client.follow`: wait for a job while reading its logs. The job is
        cancelled on the timeout, the budget, or when the task is cancelled;
        a passing status-read failure is waited out, and an error such as 401
        or 404 is raised without cancelling."""
        limit = None if max_cost_usd is None else int(round(max_cost_usd * 1_000_000))
        out = _Tail(max_output_bytes)
        seq = 0

        async def drain(_job: Any = None) -> None:
            nonlocal seq
            try:
                async for c in self.logs(job_id, after_seq=seq):
                    seq = max(seq, c.seq)
                    if on_log is not None:
                        on_log(c.text)
                    out.add(c.text)
            except PogoroError:
                pass  # logs are best effort

        try:
            done = await self.wait(job_id, timeout=timeout, max_cost_micros=limit, on_poll=drain)
        except BudgetExceeded:
            raise  # wait() already cancelled it
        except WaitTimeout:
            if cancel_on_exit:
                await asyncio.shield(asyncio.to_thread(self._c._cancel_quietly, job_id))
            raise
        except PogoroError:
            raise  # 401, 403, 404: not cancelled
        except BaseException:
            # The task was cancelled (CancelledError), interrupted, or on_log raised.
            if cancel_on_exit:
                await asyncio.shield(asyncio.to_thread(self._c._cancel_quietly, job_id))
            raise
        await drain()
        return Result(job=done, output=out.text(), truncated=out.truncated)

    async def run_many(self, commands: Any, **options: Any) -> List[Any]:
        """`Client.run_many` in a worker thread."""
        return await asyncio.to_thread(self._c.run_many, commands, **options)

    async def run_each(self, commands: Iterable[Any], **options: Any) -> AsyncIterator[Any]:
        """`Client.run_each` as an async generator: each Result as its job ends.

            async for r in client.run_each(commands, parallel=10):
                print(r.index, r.ok)

        Leaving the loop early, or cancelling the task, cancels the jobs still
        running."""
        from .client import _WAKE, _Many
        many = _Many(self._c, commands, parallel=options.pop("parallel", 4),
                     timeout=options.pop("timeout", 3600.0), max_cost_usd=options.pop("max_cost_usd", None),
                     keep_going=options.pop("keep_going", False), on_done=options.pop("on_done", None),
                     progress=options.pop("progress", None), run_options=options)
        it = iter(many)
        try:
            while True:
                # Each step blocks on the queue of finished jobs, so it runs in a thread.
                got: Any = await asyncio.to_thread(next, it, _WAKE)
                if got is _WAKE:
                    return
                yield got[1]
        finally:
            await asyncio.shield(asyncio.to_thread(many.close))

    async def whoami(self) -> Dict[str, Any]:
        return await asyncio.to_thread(self._c.whoami)

    async def billing(self) -> Dict[str, Any]:
        return await asyncio.to_thread(self._c.billing)

    async def spend(self, *, limit: int = 50) -> Dict[str, Any]:
        return await asyncio.to_thread(self._c.spend, limit=limit)

    async def get(self, job_id: str) -> Job:
        return await asyncio.to_thread(self._c.get, job_id)

    async def cancel(self, job_id: str) -> None:
        await asyncio.to_thread(self._c.cancel, job_id)

    async def list(self, *, limit: int = 50) -> List[Job]:
        return await asyncio.to_thread(self._c.list, limit=limit)

    async def wait(self, job_id: str, *, timeout: float = 600.0, poll: float = 1.0, backoff: float = 1.5,
                   max_poll: float = 15.0, max_cost_micros: Optional[int] = None,
                   on_poll: Optional[Callable[[Job], Any]] = None) -> Job:
        """`Client.wait`, polling with asyncio.sleep. A passing status-read
        failure (connection, timeout, 429, 5xx) is tried again until `timeout`."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _seconds(timeout, "timeout")
        status = "unknown"
        while True:
            try:
                # A read, retries included, may not run past the deadline.
                job = await asyncio.wait_for(self.get(job_id), max(0.05, deadline - loop.time()))
            except asyncio.TimeoutError:
                if loop.time() >= deadline:
                    raise WaitTimeout(job_id, status) from None
                continue
            except PogoroError as e:
                if not _transient(e):
                    raise
                if loop.time() >= deadline:
                    raise WaitTimeout(job_id, status) from e
                await asyncio.sleep(min(poll, max(0.0, deadline - loop.time())))
                poll = min(max_poll, poll * backoff)
                continue
            status = job.status
            if on_poll is not None:
                r = on_poll(job)
                if asyncio.iscoroutine(r):
                    await r
            if job.done:
                return job
            if max_cost_micros is not None and job.cost_micros > max_cost_micros:
                await asyncio.to_thread(self._c._cancel_quietly, job_id)
                raise BudgetExceeded(job, max_cost_micros)
            if loop.time() >= deadline:
                raise WaitTimeout(job_id, job.status)
            await asyncio.sleep(min(poll, max(0.0, deadline - loop.time())))
            poll = min(max_poll, poll * backoff)

    async def submit(self, body: Dict[str, Any], *, idempotency_key: Optional[str] = None, **options: Any) -> Job:
        """`Client.submit`: send a prepared POST /v1/jobs body (with `uploads=`,
        `transport=` and `inputs_mode=` as there)."""
        return await asyncio.to_thread(self._c.submit, body, idempotency_key=idempotency_key, **options)

    # -- the rest of Client, each in a worker thread -------------------------
    async def plan(self, *args: Any, **kwargs: Any) -> Any:
        return await self._call("plan", *args, **kwargs)

    async def prepare(self, *args: Any, **kwargs: Any) -> Any:
        return await self._call("prepare", *args, **kwargs)

    async def job_size(self) -> Dict[str, Any]:
        out: Dict[str, Any] = await self._call("job_size")
        return out

    async def output(self, job_id: str) -> str:
        out: str = await self._call("output", job_id)
        return out

    async def key_usage(self) -> Dict[str, Any]:
        out: Dict[str, Any] = await self._call("key_usage")
        return out

    async def list_keys(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = await self._call("list_keys")
        return out

    async def create_key(self, name: str, **kwargs: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = await self._call("create_key", name, **kwargs)
        return out

    async def update_key(self, key_id: str, **kwargs: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = await self._call("update_key", key_id, **kwargs)
        return out

    async def delete_key(self, key_id: str) -> None:
        await self._call("delete_key", key_id)

    async def host_stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = await self._call("host_stats")
        return out

    async def create_schedule(self, name: str, cron: str, job: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = await self._call("create_schedule", name, cron, job, **kwargs)
        return out

    async def list_schedules(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = await self._call("list_schedules")
        return out

    async def get_schedule(self, schedule_id: str) -> Dict[str, Any]:
        out: Dict[str, Any] = await self._call("get_schedule", schedule_id)
        return out

    async def update_schedule(self, schedule_id: str, **kwargs: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = await self._call("update_schedule", schedule_id, **kwargs)
        return out

    async def delete_schedule(self, schedule_id: str) -> None:
        await self._call("delete_schedule", schedule_id)

    async def default_project_id(self) -> str:
        out: str = await self._call("default_project_id")
        return out

    async def upload_artifact(self, project_id: str, name: str, data: bytes, **kwargs: Any) -> str:
        out: str = await self._call("upload_artifact", project_id, name, data, **kwargs)
        return out

    async def upload_file(self, project_id: str, name: str, path: Any, **kwargs: Any) -> str:
        out: str = await self._call("upload_file", project_id, name, path, **kwargs)
        return out

    async def list_artifacts(self, **kwargs: Any) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = await self._call("list_artifacts", **kwargs)
        return out

    async def find_artifact(self, project_id: str, name: str, **kwargs: Any) -> Optional[str]:
        out: Optional[str] = await self._call("find_artifact", project_id, name, **kwargs)
        return out

    async def download_artifact(self, artifact_id: str, **kwargs: Any) -> bytes:
        out: bytes = await self._call("download_artifact", artifact_id, **kwargs)
        return out

    async def download_file(self, artifact_id: str, path: Any) -> int:
        out: int = await self._call("download_file", artifact_id, path)
        return out

    async def put_secret(self, project_id: str, name: str, value: str) -> None:
        await self._call("put_secret", project_id, name, value)

    async def delete_secret(self, project_id: str, name: str) -> None:
        await self._call("delete_secret", project_id, name)

    async def logs(self, job_id: str, *, after_seq: int = 0, limit: int = 500,
                   part: Optional[int] = None) -> AsyncIterator[LogChunk]:
        # Page by page so a long log does not block the event loop for its whole length.
        while True:
            query = {"after_seq": after_seq, "limit": limit}
            if part is not None:
                query["part"] = int(part)
            raw = await asyncio.to_thread(self._c._request, "GET", f"/jobs/{_q(job_id)}/logs", None, query)
            page = _model(LogPage.from_api, raw, "log page")
            if not page.chunks:
                return
            fresh = [c for c in page.chunks if c.seq > after_seq]
            for chunk in fresh:
                yield chunk
            nxt = max([page.next_seq] + [c.seq for c in fresh])
            if not fresh or nxt <= after_seq:
                return  # a server that does not move past after_seq: stop, never loop
            after_seq = nxt


async def run_remote(fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any],
                     opts: Dict[str, Any]) -> Any:
    """The async path of pogoro.remote: blocking HTTP runs in worker threads and
    the wait polls with asyncio.sleep, so the event loop is never blocked."""
    from .remote import _Call, _resolve
    client, project_id = await asyncio.to_thread(_resolve, opts)
    call = await asyncio.to_thread(_Call, client, project_id, fn, args, kwargs, opts)
    try:
        job_id = await asyncio.to_thread(call.start)
        ac = AsyncClient.__new__(AsyncClient)
        ac._c = client
        try:
            job = await ac.wait(job_id, timeout=call.timeout)
        except BaseException as e:
            # Cancel on the deadline or when the task is cancelled; not on 401/403/404.
            if isinstance(e, WaitTimeout) or not isinstance(e, PogoroError):
                await asyncio.shield(asyncio.to_thread(call.abort))
            raise
        return await asyncio.to_thread(call.finish, job)
    finally:
        await asyncio.to_thread(call.cleanup)


async def run(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Async `pogoro.remote.run`: `await aio.run(fn, *args)`."""
    from .remote import RemoteFunction
    if isinstance(fn, RemoteFunction):
        return await run_remote(fn.__wrapped__, args, kwargs, fn.options)
    return await run_remote(fn, args, kwargs, {"result": "json", "serializer": "auto"})
