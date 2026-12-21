"""run_many(ordered=False), Client.run_each and AsyncClient.run_each: results as
their jobs end, and progress."""

import asyncio
import io
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock

from pogoro import BudgetExceeded, Client, PogoroError
from pogoro._progress import Progress
from pogoro.aio import AsyncClient
from pogoro.models import Job, Result

try:
    from test_accel import Coordinator
except ImportError:
    from tests.test_accel import Coordinator


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Coordinator)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}"
        cls.c = Client(cls.url, "k", sleep=lambda s: None, max_retries=2)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Coordinator.state = {}

    def posts(self):
        return Coordinator.state.get("posts", [])


class RunEach(Server):
    def test_run_each_yields_every_result_with_its_index(self):
        rs = list(self.c.run_each(["a", "b", "c"], parallel=2, progress=False))
        self.assertEqual(sorted(r.index for r in rs), [0, 1, 2])
        self.assertTrue(all(r.ok for r in rs))

    def test_run_many_unordered(self):
        rs = self.c.run_many(["a", "b", "c", "d"], parallel=4, ordered=False, progress=False)
        self.assertEqual(sorted(r.index for r in rs), [0, 1, 2, 3])
        ordered = self.c.run_many(["a", "b"], parallel=2)
        self.assertEqual([r.index for r in ordered], [0, 1])

    def test_completion_order(self):
        # "slow" polls longer: it ends last whatever its place.
        real_get = Client._get_by

        def get(client, job_id, deadline):
            job = real_get(client, job_id, deadline)
            posts = Coordinator.state["posts"]
            if posts[int(job_id[1:]) - 1]["command"][2] == "slow" and job.done and \
                    Coordinator.state["polls"][job_id] < 6:
                return Job(id=job.id, status="running", image="i")
            return job
        with mock.patch.object(Client, "_get_by", get):
            rs = list(self.c.run_each(["slow", "fast1", "fast2"], parallel=3, progress=False))
        self.assertEqual(rs[-1].index, 0)

    def test_nothing_starts_until_iterated_and_break_cancels(self):
        gen = self.c.run_each(["a", "b", "c", "d"], parallel=1, progress=False)
        self.assertEqual(self.posts(), [])
        first = next(gen)
        gen.close()
        time.sleep(0.2)
        self.assertLess(len(self.posts()), 4)
        self.assertEqual(first.index, 0)

    def test_errors_and_keep_going(self):
        Coordinator.state["refuse"] = lambda b: (400, {"code": "invalid", "message": "bad"}) \
            if b["command"][2] == "b" else None
        out = list(self.c.run_each(["a", "b"], keep_going=True, progress=False))
        self.assertEqual(len(out), 2)
        self.assertEqual(sum(isinstance(x, PogoroError) for x in out), 1)
        with self.assertRaises(PogoroError):
            list(self.c.run_each(["a", "b"], parallel=1, progress=False))

    def test_budget(self):
        Coordinator.state["cost"] = 600_000
        with self.assertRaises(BudgetExceeded):
            list(self.c.run_each(["a", "b", "c", "d"], parallel=1, max_cost_usd=1.0, progress=False))
        self.assertLessEqual(len(self.posts()), 3)

    def test_validation_happens_at_the_call(self):
        with self.assertRaises(ValueError):
            self.c.run_each(["a"], parallel=0)

    def test_async_run_each(self):
        async def main():
            ac = AsyncClient(self.url, "k", sleep=lambda s: None)
            return [r async for r in ac.run_each(["a", "b", "c"], parallel=3, progress=False)]
        rs = asyncio.run(main())
        self.assertEqual(sorted(r.index for r in rs), [0, 1, 2])

    def test_async_break_cancels(self):
        async def main():
            ac = AsyncClient(self.url, "k", sleep=lambda s: None)
            agen = ac.run_each(["a", "b", "c", "d"], parallel=1, progress=False)
            async for r in agen:
                await agen.aclose()
                return r
        r = asyncio.run(main())
        self.assertEqual(r.index, 0)
        time.sleep(0.2)
        self.assertLess(len(self.posts()), 4)

    def test_progress_line(self):
        out = io.StringIO()
        p = Progress(2, True, stream=out)
        ok = Result(job=Job(id="j", status="succeeded", image="i", running_cost_micros=1500))
        p.update(ok)
        p.update(ValueError("x"))
        p.close()
        text = out.getvalue()
        self.assertIn("pogoro: 0/2 jobs done", text)
        self.assertIn("\rpogoro: 2/2 jobs done, 1 failed, $0.0015", text)
        self.assertTrue(text.endswith("\n"))

    def test_progress_is_off_outside_notebooks(self):
        self.assertFalse(Progress(3).enabled)
        with mock.patch("pogoro._progress.in_notebook", return_value=True):
            p = Progress(3, stream=io.StringIO())
            self.assertTrue(p.enabled)
            p.close()

    def test_run_many_shows_progress_when_asked(self):
        with mock.patch("pogoro._progress.Progress.update") as upd, \
                mock.patch("pogoro._progress.Progress.close") as close, \
                mock.patch("sys.stderr", io.StringIO()):
            self.c.run_many(["a", "b"], progress=True)
        self.assertEqual(upd.call_count, 2)
        close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
