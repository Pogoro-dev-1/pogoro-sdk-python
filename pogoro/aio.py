"""Async variant. It runs the synchronous client in worker threads, so behaviour
(retries, error types, models) is identical and there is no second HTTP stack."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .client import BudgetExceeded, Client, PogoroError, WaitTimeout
from .models import Job, LogChunk, LogPage, Result


class AsyncClient:
    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None, **kwargs: Any):
        self._c = Client(base_url, token, **kwargs)

    @property
    def base_url(self) -> str:
        return self._c.base_url

    async def run(self, command: Any, legacy_command: Optional[Sequence[str]] = None, **options: Any) -> Job:
        """`Client.run`; the old form `run(image, command)` still works. The
        submit's idempotency key (`idempotency_key=` or a random one) is kept
        across its retries, as in `Client.run`."""
        return await asyncio.to_thread(self._c.run, command, legacy_command, **options)

    async def invoke(self, command: Any, *, timeout: float = 600.0, max_cost_usd: Optional[float] = None,
                     max_output_bytes: int = 1 << 20, on_log: Optional[Callable[[str], Any]] = None,
                     **run_options: Any) -> Result:
        """`Client.invoke` without blocking the event loop. Cancelling the task cancels the job."""
        job = await self.run(command, **run_options)
        limit = None if max_cost_usd is None else int(round(max_cost_usd * 1_000_000))
        chunks: List[str] = []
        seq = 0

        async def drain(_job: Any = None) -> None:
            nonlocal seq
            try:
                async for c in self.logs(job.id, after_seq=seq):
                    seq = max(seq, c.seq)
                    if on_log is not None:
                        on_log(c.text)
                    chunks.append(c.text)
            except PogoroError:
                pass  # logs are best effort

        try:
            done = await self.wait(job.id, timeout=timeout, max_cost_micros=limit, on_poll=drain)
        except BudgetExceeded:
            raise  # wait() already cancelled it
        except BaseException:
            await asyncio.shield(asyncio.to_thread(self._c._cancel_quietly, job.id))
            raise
        await drain()
        raw = "".join(chunks).encode("utf-8", "replace")
        truncated = len(raw) > max_output_bytes
        text = raw[-max_output_bytes:].decode("utf-8", "ignore") if truncated else raw.decode("utf-8")
        result = Result(job=done, output=text, truncated=truncated)
        return await asyncio.to_thread(self._c._setup_output, job, result)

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
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            job = await self.get(job_id)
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

    async def submit(self, body: Dict[str, Any], *, idempotency_key: Optional[str] = None) -> Job:
        """`Client.submit`: send a prepared POST /v1/jobs body."""
        return await asyncio.to_thread(self._c.submit, body, idempotency_key=idempotency_key)

    async def logs(self, job_id: str, *, after_seq: int = 0, limit: int = 500,
                   part: Optional[int] = None) -> AsyncIterator[LogChunk]:
        # Page by page so a long log does not block the event loop for its whole length.
        while True:
            query = {"after_seq": after_seq, "limit": limit}
            if part is not None:
                query["part"] = int(part)
            raw = await asyncio.to_thread(self._c._request, "GET", f"/jobs/{job_id}/logs", None, query)
            page = LogPage.from_api(raw)
            if not page.chunks:
                return
            for chunk in page.chunks:
                yield chunk
            after_seq = max(page.next_seq, page.chunks[-1].seq)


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
        except BaseException:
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
