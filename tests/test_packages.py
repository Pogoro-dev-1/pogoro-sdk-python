"""pogoro.packages and packages="auto": the job gets the packages the code
uses, at the versions installed here."""

import importlib.metadata
import importlib.util
import json
import os
import pickle
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import pogoro
from pogoro import packages as P
from pogoro import remote as R
from pogoro.client import Client

try:
    from _local import Local
except ImportError:
    from tests._local import Local

HAS_TOML = sys.version_info >= (3, 11) or importlib.util.find_spec("tomli") is not None
HAS_CLOUDPICKLE = importlib.util.find_spec("cloudpickle") is not None
# A package that is installed wherever these tests run with a pip-made venv
# or the system Python: pick whichever is here.
FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
_ENV = P._marker_env()
PIN_TARGET = next((m for m in ("numpy", "mypy", "pip") if importlib.util.find_spec(m)), None)


def uses_json_and_numpy(x):
    import json
    import numpy  # noqa: F401
    return json.dumps(x)


def write(d, name, text):
    path = os.path.join(d, name)
    with open(path, "w") as f:
        f.write(text)
    return path


class Scanning(unittest.TestCase):
    def test_modules_in_source(self):
        src = "import os, numpy as np\nfrom scipy.stats import norm\n    import torch.nn\nfrom . import local\n"
        self.assertEqual(P.modules_in_source(src), ["os", "numpy", "scipy", "torch"])

    def test_modules_in_pickle(self):
        data = pickle.dumps((json.dumps, unittest.TestCase, "unittest.mock", "not a module"))
        mods = P.modules_in_pickle(data)
        self.assertIn("json", mods)
        self.assertIn("unittest", mods)
        self.assertEqual(P.modules_in_pickle(b"not a pickle"), [])

    def test_stdlib_and_unknown_modules_are_left_out(self):
        self.assertEqual(P.for_modules(["os", "json", "no_such_module_here", "pogoro"]), [])

    @unittest.skipUnless(PIN_TARGET, "no third-party package installed")
    def test_pins_the_installed_version(self):
        dist = {"numpy": "numpy", "mypy": "mypy", "pip": "pip"}[PIN_TARGET]
        pins = P.for_modules([PIN_TARGET + ".sub", "os"])
        if dist == "pip":  # never pinned
            self.assertEqual(pins, [])
            return
        self.assertEqual(pins, [f"{dist}=={importlib.metadata.version(dist).split('+')[0]}"])
        self.assertEqual(P.for_modules([PIN_TARGET], skip=[dist]), [])

    def test_local_version_label_is_dropped(self):
        self.assertEqual(P._public_version("2.5.0+cpu"), "2.5.0")

    def test_local_installs_are_left_out_with_a_warning(self):
        dist = mock.Mock(version="1.0")
        dist.read_text.return_value = json.dumps({"url": "file:///src/mine", "dir_info": {"editable": True}})
        with mock.patch.object(P, "_module_index", return_value={"mine": ["mine"]}), \
                mock.patch.object(P.metadata, "distribution", return_value=dist), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(P.for_modules(["mine"]), [])
        self.assertIn("local folder", str(caught[0].message))

    def test_local_modules(self):
        self.assertEqual(P.local_modules(["os", "json", "pogoro", "no_such_module_here"]), [])
        self.assertIn(__name__.split(".")[0], P.local_modules([__name__]))  # this test file
        local = mock.Mock(**{"read_text.return_value": json.dumps({"url": "file:///src", "dir_info": {}})})
        with mock.patch.dict(sys.modules, {"mine": mock.Mock(__file__="/site-packages/mine/__init__.py")}), \
                mock.patch.object(P, "_module_index", return_value={"mine": ["mine"]}), \
                mock.patch.object(P.metadata, "distribution", return_value=local):
            self.assertEqual(P.local_modules(["mine.sub"]), ["mine"])  # an editable install is your own code

    def test_for_code_reads_command_and_sources(self):
        with mock.patch.object(P, "_module_index", return_value={"numpy": ["numpy"], "torch": ["torch"]}), \
                mock.patch.object(P.metadata, "distribution",
                                  side_effect=lambda n: mock.Mock(version="9.1", **{"read_text.return_value": None})):
            self.assertEqual(P.for_code("python -c 'import numpy'", {"a.py": "import torch\n"}),
                             ["numpy==9.1", "torch==9.1"])
            # The pytorch image already has torch and NumPy.
            self.assertEqual(P.for_code("python a.py", {"a.py": "import torch, numpy\n"},
                                        image=pogoro.RUNTIMES["pytorch"].image), [])


class Files(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def test_requirements(self):
        write(self.d, "base.txt", "requests>=2\n")
        path = write(self.d, "requirements.txt", "\n".join([
            "# comment", "numpy==2.1  # pinned", "-r base.txt", "pandas ; python_version >= '3.0'",
            "pywin32==306; sys_platform == 'win32'", "-e .", "--index-url https://example.org/simple",
            "torch @ https://example.org/torch.whl", "scipy==1.13 \\", "    --hash=sha256:abc", ""]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = P.from_file(path)
        self.assertEqual(got, ["numpy==2.1", "requests>=2", "pandas", "scipy==1.13"])
        self.assertEqual(len(caught), 3)  # -e, --index-url and the URL

    @unittest.skipUnless(HAS_TOML, "needs tomllib (3.11+) or tomli")
    def test_pyproject(self):
        path = write(self.d, "pyproject.toml", '[project]\nname = "x"\ndependencies = ["numpy>=2", '
                                               '"colorama; platform_system == \'Windows\'", "rich[jupyter] ~= 13.0"]\n')
        self.assertEqual(P.from_file(path), ["numpy>=2", "rich[jupyter]~=13.0"])

    @unittest.skipUnless(HAS_TOML, "needs tomllib (3.11+) or tomli")
    def test_pylock(self):
        path = write(self.d, "pylock.toml", "\n".join([
            'lock-version = "1.0"', "[[packages]]", 'name = "numpy"', 'version = "2.1.0"',
            "[[packages]]", 'name = "pywin32"', 'version = "306"', "marker = \"sys_platform == 'win32'\"",
            "[[packages]]", 'name = "mine"', "directory = { path = \".\" }", ""]))
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            self.assertEqual(P.from_file(path), ["numpy==2.1.0"])

    @unittest.skipUnless(HAS_TOML, "needs tomllib (3.11+) or tomli")
    def test_uv_lock(self):
        # A real lock from `uv lock` (tests/fixtures/uv_lock/pyproject.toml). What
        # `uv export --no-hashes --format requirements-txt --no-dev` gives for it,
        # with markers applied for Linux on Python 3.11+: the editable project,
        # ../mylib and the git package are left out (two warnings).
        path = os.path.join(FIXTURES, "uv_lock", "uv.lock")
        want = ["certifi==2026.11.20", "charset-normalizer==3.5.3", "click==8.5.1", "idna==3.21",
                "pysocks==1.7.1", "requests==2.34.2", "six==1.17.0", "urllib3==2.8.0"]
        with mock.patch.object(P, "_marker_env", lambda: dict(_ENV, python_version="3.12",
                                                              python_full_version="3.12.4")):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(P.from_file(path), want)
            self.assertEqual(sorted(str(w.message).split("leaving out ")[1].split()[0] for w in caught), ["iniconfig", "mylib"])
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                self.assertEqual(P.from_file(path, extras=["fast"]), want)  # fast = idna, already in
        with mock.patch.object(P, "_marker_env", lambda: dict(_ENV, python_version="3.10",
                                                              python_full_version="3.10.12")):
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                self.assertIn("tomli==2.5.0", P.from_file(path))  # tomli; python_full_version < '3.11'

    @unittest.skipUnless(HAS_TOML, "needs tomllib (3.11+) or tomli")
    def test_uv_lock_forks_and_extras(self):
        # Versions that differ by Python version are told apart by the edge's
        # version; an edge's `extra` pulls in that package's optional dependencies.
        reg = '{ registry = "https://pypi.org/simple" }'
        path = write(self.d, "uv.lock", "\n".join([
            "version = 1", "revision = 3", 'requires-python = ">=3.9"',
            "[[package]]", 'name = "app"', 'version = "0.1.0"', 'source = { virtual = "." }',
            "dependencies = [",
            f'  {{ name = "numpy", version = "2.0.2", source = {reg}, marker = "python_full_version < \'3.10\'" }},',
            f'  {{ name = "numpy", version = "2.2.6", source = {reg}, marker = "python_full_version == \'3.10.*\'" }},',
            f'  {{ name = "numpy", version = "2.5.5", source = {reg}, marker = "python_full_version >= \'3.11\'" }},',
            '  { name = "pywin32", marker = "sys_platform == \'win32\'" },',
            '  { name = "web", extra = ["socks"] },', "]",
            "[package.optional-dependencies]", 'gpu = [{ name = "cupy" }]',
            "[package.dev-dependencies]", 'dev = [{ name = "pytest" }]',
            *[f"[[package]]\nname = \"{n}\"\nversion = \"{v}\"\nsource = {reg}"
              for n, v in [("numpy", "2.0.2"), ("numpy", "2.2.6"), ("numpy", "2.5.5"), ("pywin32", "306"),
                           ("pysocks", "1.7.1"), ("cupy", "13.0"), ("pytest", "8.0")]],
            "[[package]]", 'name = "web"', 'version = "1.0"', f"source = {reg}",
            "[package.optional-dependencies]", 'socks = [{ name = "pysocks" }]', ""]))
        for full, numpy in [("3.9.1", "2.0.2"), ("3.10.4", "2.2.6"), ("3.12.0", "2.5.5")]:
            env = dict(_ENV, python_version=".".join(full.split(".")[:2]), python_full_version=full)
            with mock.patch.object(P, "_marker_env", lambda env=env: env):
                self.assertEqual(P.from_file(path), [f"numpy=={numpy}", "pysocks==1.7.1", "web==1.0"])
        self.assertIn("cupy==13.0", P.from_file(path, extras=["gpu"]))

    def test_uv_lock_is_a_file_spec(self):
        self.assertTrue(P.is_file_spec("sub/uv.lock"))

    def test_markers(self):
        for marker, want in [("sys_platform == 'linux'", True), ("os_name != 'posix'", False),
                             ("python_version >= '3.9' and platform_system == 'Linux'", True),
                             ("(python_version < '3' or extra == 'gpu')", False),
                             ("'linux' in sys_platform", True), ("python_version ~= '3.0'", True),
                             (f"python_full_version == '{sys.version_info[0]}.{sys.version_info[1]}.*'", True),
                             (f"python_full_version != '{sys.version_info[0]}.*'", False),
                             ("python_full_version == '2.7.*'", False),
                             ("this is not a marker ===", True)]:
            self.assertEqual(P._marker_true(marker), want, marker)

    def test_unknown_string_is_refused(self):
        with self.assertRaises(ValueError):
            P.resolve("numpy")


class Run(unittest.TestCase):
    def setUp(self):
        self.c = Client("https://pogoro.example", "k")

    def test_run_with_auto_and_a_file(self):
        with mock.patch.object(P, "for_code", return_value=["numpy==2.1"]) as fc:
            _, argv, body = self.c.prepare("python fit.py", packages="auto")
        fc.assert_called_once()
        self.assertIn("'numpy==2.1'", argv[2])
        with tempfile.TemporaryDirectory() as d:
            path = write(d, "requirements.txt", "pandas==2.2\n")
            _, argv, _ = self.c.prepare("python fit.py", packages=path)
        self.assertIn("'pandas==2.2'", argv[2])

    def test_run_sends_the_pins(self):
        sent = []
        with mock.patch.object(Client, "_exchange", side_effect=lambda *a, **k: (
                sent.append(a[2]) or {"id": "j1", "status": "queued", "image": "i"}, {})), \
                mock.patch.object(P, "_module_index", return_value={"numpy": ["numpy"]}), \
                mock.patch.object(P.metadata, "distribution",
                                  return_value=mock.Mock(version="2.0.1", **{"read_text.return_value": None})):
            self.c.run("python fit.py", packages="auto", sources={"fit.py": "import numpy\n"})
        self.assertIn("'numpy==2.0.1'", sent[0]["command"][2])


class RemoteAuto(unittest.TestCase):
    def setUp(self):
        self.c = Local()
        R.configure(self.c)
        self.addCleanup(R.configure, None)

    def test_function_source_imports_are_pinned(self):
        with mock.patch.object(P, "_module_index", return_value={"numpy": ["numpy"]}), \
                mock.patch.object(P.metadata, "distribution",
                                  return_value=mock.Mock(version="2.0.1", **{"read_text.return_value": None})):
            call = R._Call(self.c, "proj", uses_json_and_numpy, (1,), {}, {"packages": "auto"})
        self.assertIn("'numpy==2.0.1'", call.command[2])
        self.assertNotIn("json==", call.command[2])

    @unittest.skipUnless(HAS_CLOUDPICKLE, "needs cloudpickle")
    def test_cloudpickle_call_pins_what_the_pickle_names(self):
        import cloudpickle
        fn = pogoro.function(packages="auto", client=self.c)(lambda x: x)
        call = R._Call(self.c, "proj", fn.__wrapped__, (1,), {}, fn.options)
        self.assertIn(f"'cloudpickle=={cloudpickle.__version__}'", call.command[2])


if __name__ == "__main__":
    unittest.main()
