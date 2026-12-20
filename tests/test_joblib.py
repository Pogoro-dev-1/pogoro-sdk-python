"""pogoro.joblib: the "pogoro" joblib backend, with real joblib (and scikit-learn
when installed). Skipped without joblib and cloudpickle."""

import importlib.util
import unittest

import pogoro.joblib
from pogoro import remote as R

try:
    from _local import Local, Slow
except ImportError:
    from tests._local import Local, Slow

HAS_JOBLIB = importlib.util.find_spec("joblib") is not None and importlib.util.find_spec("cloudpickle") is not None
HAS_SKLEARN = HAS_JOBLIB and importlib.util.find_spec("sklearn") is not None


def square(x):
    return x * x


def explode(x):
    if x == 3:
        raise ValueError("three")
    return x


@unittest.skipUnless(HAS_JOBLIB, "needs joblib and cloudpickle")
class JoblibBackend(unittest.TestCase):
    def setUp(self):
        import joblib
        self.joblib = joblib
        self.c = Local()
        pogoro.joblib.register(client=self.c, trust_hosts=True)

    def test_parallel_runs_batches_as_jobs(self):
        joblib = self.joblib
        with joblib.parallel_config(backend="pogoro", n_jobs=4):
            out = joblib.Parallel()(joblib.delayed(square)(x) for x in range(30))
        self.assertEqual(out, [x * x for x in range(30)])
        # One batch per worker (30 // 4 = 7 tasks each, and the 2 left over).
        self.assertEqual(len(self.c.jobs), 5)
        command = self.c.jobs[0][1][2]
        self.assertIn("'joblib==", command)  # packages="auto" pinned what the batch uses
        self.assertNotIn("pogoro==", command)

    def test_batch_size_makes_more_jobs(self):
        joblib = self.joblib
        with joblib.parallel_config(backend="pogoro", n_jobs=2):
            out = joblib.Parallel(batch_size=2)(joblib.delayed(square)(x) for x in range(8))
        self.assertEqual(out, [x * x for x in range(8)])
        self.assertEqual(len(self.c.jobs), 4)

    def test_pre_dispatch_is_restored(self):
        joblib = self.joblib
        with joblib.parallel_config(backend="pogoro", n_jobs=2):
            p = joblib.Parallel()
            p(joblib.delayed(square)(x) for x in range(4))
        self.assertEqual(p.pre_dispatch, "2 * n_jobs")

    def test_options_from_parallel_config(self):
        joblib = self.joblib
        with joblib.parallel_config(backend="pogoro", n_jobs=2, cpu=3, packages=[]):
            joblib.Parallel()(joblib.delayed(square)(x) for x in range(2))
        image, command, body = self.c.jobs[0]
        self.assertEqual(body["cpu"], 3)
        self.assertNotIn("joblib==", command[2])

    def test_needs_trust_hosts(self):
        joblib = self.joblib
        pogoro.joblib.register(client=self.c)
        with joblib.parallel_config(backend="pogoro", n_jobs=2):
            with self.assertRaises(R.RemoteError) as cm:
                joblib.Parallel()(joblib.delayed(square)(x) for x in range(2))
        self.assertEqual(cm.exception.code, "pickle_requires_trust_hosts")
        self.assertEqual(self.c.jobs, [])

    def test_task_error_is_raised(self):
        joblib = self.joblib
        with joblib.parallel_config(backend="pogoro", n_jobs=2):
            with self.assertRaises(R.RemoteError) as cm:
                joblib.Parallel()(joblib.delayed(explode)(x) for x in range(6))
        self.assertEqual(cm.exception.remote_type, "ValueError")

    def test_n_jobs(self):
        backend = pogoro.joblib.backend_class()(trust_hosts=True)
        self.assertEqual(backend.effective_n_jobs(-1), pogoro.joblib.ALL_JOBS)
        self.assertEqual(backend.effective_n_jobs(-2), pogoro.joblib.ALL_JOBS - 1)
        self.assertEqual(backend.effective_n_jobs(None), 4)
        with self.assertRaises(ValueError):
            backend.effective_n_jobs(0)

    def test_abort_cancels_running_jobs(self):
        slow = Slow()
        backend = pogoro.joblib.backend_class()(client=slow, trust_hosts=True)
        backend.configure(n_jobs=2)
        f = backend.submit(lambda: 1)
        for _ in range(300):
            if f.job_id:
                break
            import time
            time.sleep(0.01)
        backend.abort_everything(ensure_ready=False)
        self.assertTrue(f.cancelled())
        self.assertEqual(slow.cancelled, [f.job_id])

    @unittest.skipUnless(HAS_SKLEARN, "needs scikit-learn")
    def test_scikit_learn_n_jobs(self):
        from sklearn.datasets import load_iris
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        X, y = load_iris(return_X_y=True)
        with self.joblib.parallel_config(backend="pogoro", n_jobs=3):
            scores = cross_val_score(LogisticRegression(max_iter=500), X, y, cv=3, n_jobs=3)
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(s > 0.8 for s in scores))
        self.assertEqual(len(self.c.jobs), 3)
        command = self.c.jobs[0][1][2]
        for pin in ("scikit-learn==", "numpy==", "joblib=="):
            self.assertIn(pin, command)


class WithoutJoblib(unittest.TestCase):
    @unittest.skipIf(HAS_JOBLIB, "joblib is installed")
    def test_clear_error(self):
        with self.assertRaises(ImportError) as cm:
            pogoro.joblib.register()
        self.assertIn("pip install joblib", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
