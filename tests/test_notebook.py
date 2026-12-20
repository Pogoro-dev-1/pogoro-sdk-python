"""Notebooks: _repr_html_ for Job and Result, and the %%pogoro magics."""

import importlib.util
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import pogoro
from pogoro import notebook
from pogoro.models import Job, Result

HAS_IPYTHON = importlib.util.find_spec("IPython") is not None


class FakeClient:
    def __init__(self, status="succeeded", exit_code=0):
        self.calls = []
        self.status, self.exit_code = status, exit_code

    def invoke(self, command, **opts):
        self.calls.append((command, opts))
        opts["on_log"]("hello\n")
        return Result(job=Job(id="j1", status=self.status, image="i", exit_code=self.exit_code),
                      output="hello\n")

    def get(self, job_id):
        return Job(id=job_id, status="running", image="i", cpu=2, ram_mb=4096, running_cost_micros=2500)


class Html(unittest.TestCase):
    def test_job_html_is_compact_escaped_and_link_free(self):
        job = Job(id="j<1>", status="failed", image="i", exit_code=3, cpu=2, ram_mb=2048,
                  running_cost_micros=12_300, failure_reason="<oom>", fallback="no GPU fits")
        text = job._repr_html_()
        self.assertIn("j&lt;1&gt;", text)
        self.assertIn("failed", text)
        self.assertIn("exit 3", text)
        self.assertIn("$0.0123", text)
        self.assertIn("&lt;oom&gt;", text)
        self.assertIn("on CPUs: no GPU fits", text)
        self.assertNotIn("<a ", text)
        self.assertNotIn("http", text)

    def test_result_html_shows_the_last_lines(self):
        out = "".join(f"line {i}\n" for i in range(50)) + "<b>\n"
        text = Result(job=Job(id="j", status="succeeded", image="i"), output=out)._repr_html_()
        self.assertIn("&lt;b&gt;", text)
        self.assertIn("line 49", text)
        self.assertNotIn("line 10\n", text)
        self.assertIn("last 20 lines", text)


class Magics(unittest.TestCase):
    def setUp(self):
        self.client = FakeClient()
        pogoro.set_default_client(self.client)
        self.addCleanup(pogoro.set_default_client, None)

    def test_cell_magic_runs_the_cell(self):
        out = io.StringIO()
        with redirect_stdout(out):
            notebook.cell_magic("--gpu-enabled --cpu 2 --packages numpy,pandas --timeout 30", "print(1)\n")
        command, opts = self.client.calls[0]
        self.assertEqual(command, ["python", "-c", "print(1)\n"])
        self.assertEqual(opts["packages"], ["numpy", "pandas"])
        self.assertEqual((opts["cpu"], opts["gpu_enabled"], opts["timeout"]), (2, True, 30.0))
        self.assertEqual(opts["sources"], {"cell.py": "print(1)\n"})
        self.assertEqual(out.getvalue(), "hello\n")

    def test_packages_auto(self):
        with redirect_stdout(io.StringIO()):
            notebook.cell_magic("--packages auto", "import numpy")
        self.assertEqual(self.client.calls[0][1]["packages"], "auto")

    def test_bad_options_print_usage(self):
        err = io.StringIO()
        with redirect_stderr(err):
            notebook.cell_magic("--cpu lots", "print(1)")
        self.assertEqual(self.client.calls, [])
        self.assertIn("usage: %%pogoro", err.getvalue())

    def test_failure_is_reported(self):
        pogoro.set_default_client(FakeClient("failed", 2))
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            notebook.cell_magic("", "raise SystemExit(2)")
        self.assertIn("job j1 failed (exit code 2)", err.getvalue())

    def test_status_magic(self):
        job = notebook.status_magic(" job-9 ")
        self.assertEqual(job.id, "job-9")
        with redirect_stderr(io.StringIO()):
            self.assertIsNone(notebook.status_magic(""))

    @unittest.skipUnless(HAS_IPYTHON, "needs IPython")
    def test_load_ext_in_ipython(self):
        from IPython.core.interactiveshell import InteractiveShell
        shell = InteractiveShell.instance()
        self.addCleanup(InteractiveShell.clear_instance)
        shell.run_line_magic("load_ext", "pogoro")
        out = io.StringIO()
        with redirect_stdout(out):
            shell.run_cell_magic("pogoro", "--cpu 4", "print('hi')")
        self.assertEqual(self.client.calls[0][1]["cpu"], 4)
        job = shell.run_line_magic("pogoro_status", "j7")
        self.assertEqual(job.status, "running")
        self.assertIn("4096 MiB", job._repr_html_())

    def test_load_extension_registers_both(self):
        shell = mock.Mock()
        pogoro.load_ipython_extension(shell)
        names = sorted(c.kwargs["magic_name"] for c in shell.register_magic_function.call_args_list)
        self.assertEqual(names, ["pogoro", "pogoro_status"])


if __name__ == "__main__":
    unittest.main()
