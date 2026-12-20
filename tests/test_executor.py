"""pogoro.Executor: a concurrent.futures.Executor whose calls run as jobs."""

import concurrent.futures as cf
import importlib.util
import json
import time
import unittest

import pogoro
from pogoro import remote as R

try:
    from _local import Local, Slow
except ImportError:
    from tests._local import Local, Slow

HAS_CLOUDPICKLE = importlib.util.find_spec("cloudpickle") is not None


def square(x):
    return x * x


def fails(x):
    raise ValueError(f"bad {x}")


@pogoro.function(cpu=3)
def triple(x):
    return 3 * x


class ExecutorTests(unittest.TestCase):
    def test_is_a_stdlib_executor(self):
        self.assertTrue(issubclass(pogoro.Executor, cf.Executor))
        self.assertTrue(issubclass(pogoro.JobFuture, cf.Future))

    def test_submit_map_and_as_completed(self):
        c = Local()
        with pogoro.Executor(c, parallel=3, ram_mb=1024) as ex:
            self.assertEqual(list(ex.map(square, range(6))), [0, 1, 4, 9, 16, 25])
            futures = [ex.submit(square, i) for i in range(4)]
            self.assertEqual(sorted(f.result() for f in cf.as_completed(futures)), [0, 1, 4, 9])
            self.assertTrue(all(f.job_id and f.job_id.startswith("job-") for f in futures))
        self.assertEqual(len(c.jobs), 10)
        self.assertTrue(all(body["ram_mb"] == 1024 for _, _, body in c.jobs))
        payload = json.loads(c.artifacts[c.jobs[0][2]["inputs"][0]["artifact"]])
        self.assertEqual(payload["mode"], "source")  # a plain def with JSON arguments needs no cloudpickle

    def test_max_workers_is_parallel(self):
        ex = pogoro.Executor(Local(), max_workers=7)
        self.assertEqual(ex.parallel, 7)
        ex.shutdown()
        with self.assertRaises(ValueError):
            pogoro.Executor(Local(), parallel=0)

    def test_errors_go_to_the_future(self):
        with pogoro.Executor(Local()) as ex:
            f = ex.submit(fails, 2)
            with self.assertRaises(R.RemoteError) as cm:
                f.result()
            self.assertEqual(cm.exception.remote_type, "ValueError")
            self.assertIsInstance(f.exception(), R.RemoteError)

    def test_decorated_function_keeps_its_options(self):
        c = Local()
        with pogoro.Executor(c, cpu=1, ram_mb=512) as ex:
            self.assertEqual(ex.submit(triple, 5).result(), 15)
        body = c.jobs[0][2]
        self.assertEqual((body["cpu"], body["ram_mb"]), (3, 512))

    def test_no_submit_after_shutdown(self):
        ex = pogoro.Executor(Local())
        ex.shutdown()
        with self.assertRaises(RuntimeError):
            ex.submit(square, 1)

    def test_cancel_cancels_the_running_job(self):
        c = Slow()
        ex = pogoro.Executor(c, parallel=1)
        f = ex.submit(square, 3)
        for _ in range(200):
            if f.running() and f.job_id:
                break
            time.sleep(0.01)
        self.assertTrue(f.running())
        self.assertTrue(f.cancel())
        self.assertTrue(f.cancelled())
        with self.assertRaises(cf.CancelledError):
            f.result(timeout=5)
        self.assertEqual(c.cancelled, [f.job_id])
        done, _ = cf.wait([f], timeout=5)  # a cancelled future counts as done
        self.assertEqual(done, {f})
        ex.shutdown()

    def test_shutdown_cancel_futures_cancels_running_and_pending(self):
        c = Slow()
        ex = pogoro.Executor(c, parallel=2)
        fs = [ex.submit(square, i) for i in range(5)]
        for _ in range(300):
            if sum(1 for f in fs if f.job_id) >= 2:
                break
            time.sleep(0.01)
        ex.shutdown(wait=True, cancel_futures=True)
        self.assertTrue(all(f.cancelled() for f in fs))
        self.assertEqual(len(c.jobs), 2)  # the pending three never started
        self.assertEqual(sorted(c.cancelled), sorted(f.job_id for f in fs if f.job_id))

    def test_error_in_with_block_cancels_jobs(self):
        c = Slow()
        with self.assertRaises(KeyError):
            with pogoro.Executor(c, parallel=2) as ex:
                f = ex.submit(square, 1)
                for _ in range(300):
                    if f.job_id:
                        break
                    time.sleep(0.01)
                raise KeyError("stop")
        self.assertTrue(f.cancelled())
        self.assertEqual(c.cancelled, [f.job_id])

    def test_finishes_when_the_job_ends(self):
        c = Slow()
        with pogoro.Executor(c) as ex:
            f = ex.submit(square, 4)
            c.release.set()
            self.assertEqual(f.result(timeout=10), 16)

    def test_timeout_cancels_the_job(self):
        c = Slow()
        with pogoro.Executor(c, timeout=0.05) as ex:
            f = ex.submit(square, 4)
            self.assertIsInstance(f.exception(timeout=10), pogoro.WaitTimeout)
        self.assertIn(f.job_id, c.cancelled)

    @unittest.skipUnless(HAS_CLOUDPICKLE, "needs cloudpickle")
    def test_lambdas_and_closures(self):
        k = 10
        with pogoro.Executor(Local()) as ex:
            self.assertEqual(list(ex.map(lambda x: x + k, [1, 2])), [11, 12])
            # This test module is not an installed package, so the job could
            # not import it: it is shipped by value.
            self.assertEqual(ex.submit(lambda: square(5)).result(), 25)

    @unittest.skipIf(HAS_CLOUDPICKLE, "cloudpickle is installed")
    def test_lambda_without_cloudpickle_says_what_to_install(self):
        with pogoro.Executor(Local()) as ex:
            err = ex.submit(lambda: 1).exception()
        self.assertEqual(err.code, "cloudpickle_missing")


if __name__ == "__main__":
    unittest.main()
