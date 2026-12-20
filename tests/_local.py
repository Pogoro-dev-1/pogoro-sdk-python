"""A coordinator stand-in for Executor, joblib and notebook tests: each job's
bootstrap runs here, with this interpreter (see test_remote.LocalCoordinator)."""

import threading

try:
    from test_remote import LocalCoordinator
except ImportError:  # run as tests.test_x
    from tests.test_remote import LocalCoordinator

from pogoro.models import Job


class Local(LocalCoordinator):
    """LocalCoordinator that can cancel, numbers its jobs and is thread-safe."""

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.cancelled = []
        self.n = 0

    def run(self, image, command, **body):
        with self.lock:
            self.n += 1
            n = self.n
        job = super().run(image, command, **body)
        return Job(id=f"job-{n}", status="queued", image=job.image)

    def cancel(self, job_id):
        with self.lock:
            self.cancelled.append(job_id)


class Slow(Local):
    """Jobs run until cancelled (or until `release` is set)."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()

    def get(self, job_id):
        with self.lock:
            if job_id in self.cancelled:
                return Job(id=job_id, status="cancelled", image="x")
        if self.release.is_set():
            return Job(id=job_id, status="succeeded", image="x")
        return Job(id=job_id, status="running", image="x")
