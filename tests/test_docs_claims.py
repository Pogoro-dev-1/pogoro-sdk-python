"""What the README, CHANGELOG and docstrings claim about idempotency keys,
setup jobs and outputs (0.5.2 corrections), and the release version."""
import re
import unittest
from pathlib import Path

import pogoro
from pogoro import client as C

ROOT = Path(__file__).parents[1]


def flat(text):
    return " ".join(text.split())


class DocsClaims(unittest.TestCase):
    def setUp(self):
        self.readme = flat((ROOT / "README.md").read_text(encoding="utf-8"))
        self.changelog = flat((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))

    def test_the_key_cpu_answer_is_stated_wherever_another_job_is_said_to_be_refused(self):
        self.assertNotIn("Only the request that was refused is sent again: a later call with the key for "
                         "another job is never answered with the earlier job", self.readme)
        self.assertNotIn("raises, and never gets the earlier job", self.changelog)
        self.assertIn("The coordinator answers every submit with `key` that way while `key` has no record of "
                      "its own, whatever the body", self.readme)
        self.assertIn("so the SDK's resend never answers a later call with the key for another job with the "
                      "earlier job. (The coordinator itself still does", self.readme)
        self.assertIn("It does so whatever the body, so a call with that key for another job gets that CPU "
                      "job back too", self.changelog)
        self.assertIn("(except a key that only a 0.5.0 CPU fallback used; see below)", self.readme)
        self.assertNotIn("(a different body) still raises `IdempotencyKeyReused`. Use a new key", self.changelog)
        self.assertIn("still raises `IdempotencyKeyReused` (unless the key's only record is a 0.5.0 `key:cpu` "
                      "fallback", self.changelog)
        self.assertIn("whatever the body", flat(C.Client.run.__doc__ or ""))

    def test_a_redelivery_whose_setup_job_failed_is_described_fully(self):
        # Every such claim goes on to say it may send the next setup key and
        # raises setup_failed once :1-:3 have all failed.
        for text in (self.readme, self.changelog):
            claims = [m.end() for m in re.finditer(r"setup job failed gets its job back", text)]
            self.assertTrue(claims)
            for end in claims:
                self.assertIn("setup_failed", text[end:end + 500])
                self.assertIn("dependency_failed", text[end:end + 700])
        self.assertIn("Once `:1`, `:2` and `:3` have all failed, the retry raises `PogoroError` with code "
                      "`setup_failed`", self.readme)
        self.assertIn("which may send one more setup job before the job comes back", self.readme)
        self.assertIn("so `job.status` reads `waiting`; `wait` and `follow` read it again and show it "
                      "`cancelled`, with `failure_reason` `dependency_failed`", self.readme)
        self.assertIn("Preparing it may first send the next setup key (`:2`, `:3`), and once `:1` to `:3` have "
                      "all failed it raises `setup_failed` instead. The job comes back as first stored "
                      "(`job.status` reads `waiting`); `wait` and `follow` show it `cancelled` with "
                      "`failure_reason` `dependency_failed`", self.changelog)

    def test_outputs_are_not_said_to_be_listed_from_the_job_start(self):
        doc = flat(C.Client._artifacts_ready.__doc__ or "")
        self.assertNotIn("from the moment the job starts", doc)
        self.assertIn("only once that job has succeeded", doc)

    def test_lost_and_preempted_setup_jobs_are_documented_as_alive(self):
        self.assertIn("A setup job that is `lost` or `preempted` is still used", self.readme)
        self.assertIn("lost", flat(C._setup_alive.__doc__ or ""))

    def test_the_release_version(self):
        self.assertEqual(pogoro.__version__, "0.5.2")
        self.assertEqual(C.USER_AGENT, "pogoro-python/0.5.2")
        first = re.search(r"^## (\S+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
        self.assertEqual(first.group(1), "0.5.2")


if __name__ == "__main__":
    unittest.main()
