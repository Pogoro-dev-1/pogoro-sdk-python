"""CUDA libraries: the table, detection, refusals before submit, packages for
GPU jobs (setup job, cache, prefix) and the CPU stand-ins in pogoro.accel."""

import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pogoro import Client, PogoroError, auto, cuda_libs, gpu_setup
from pogoro.client import _Setups, setup_idempotency_key as gpu_setup_key
from pogoro.runtimes import ACCEL_DIR, RUNTIMES, build_job

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = pathlib.Path(__file__).resolve().parent / "shared"
# pgr-setup: + SHA-256 of the canonical JSON (sorted keys, no whitespace, UTF-8)
# of the shared example's setup body: the same in the Node and Rust SDKs.
SHARED_EXAMPLE_SETUP_KEY = "pgr-setup:3105a0b2f810ab6cbfbd7c91f3288348b53c23ed23f3c45a1a24bac4a7a7eb9f"
PYTORCH = RUNTIMES["pytorch"].image


def _bsdtar():
    try:
        out = subprocess.run(["tar", "--version"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "bsdtar" in out


BSDTAR = _bsdtar()


def has(*mods):
    try:
        return all(importlib.util.find_spec(m) is not None for m in mods)
    except ImportError:
        return False


class Table(unittest.TestCase):
    def test_shared_copy_is_pinned(self):
        self.assertEqual((ROOT / "pogoro" / "cuda_libs.json").read_bytes(), (SHARED / "cuda_libs.json").read_bytes(),
                         "cuda_libs.json changed: run scripts/accel-shim.py and copy tests/shared/cuda_libs.json "
                         "to the Node and Rust SDKs and the CLI")

    def test_gpu_setup_is_pinned(self):
        pin = json.loads((SHARED / "gpu_setup.json").read_text())
        self.assertEqual(pin["unpack_prefix"], gpu_setup.UNPACK_PREFIX,
                         "gpu_setup.py changed: run scripts/accel-shim.py and copy tests/shared/gpu_setup.json")
        self.assertEqual((pin["parts"], pin["pkgs_dir"], pin["layout"]),
                         (list(gpu_setup.PARTS), gpu_setup.PKGS_DIR, gpu_setup.LAYOUT))
        ex = pin["example"]
        libs = cuda_libs.detect("python video.py", ex["sources"], ex["packages"])
        ps = gpu_setup.package_set(ex["image"], ex["packages"], libs, known_image=True)
        self.assertEqual((ps.key, list(ps.packages)), (ex["key"], ex["install"]))
        self.assertEqual(gpu_setup.setup_job(ps, "proj-1"), ex["setup_job"])

    def test_entries_are_well_formed(self):
        libs = cuda_libs.table()
        ids = [lib.id for lib in libs]
        self.assertEqual(len(ids), len(set(ids)))
        for lib in libs:
            self.assertIn(lib.cpu, ("standin", "native", "none"), lib.id)
            self.assertEqual(bool(lib.standin), lib.cpu == "standin", lib.id)
            self.assertTrue(lib.index_url == "" or lib.index_url.startswith("https://"), lib.id)
            raw = lib.raw
            self.assertTrue(any(raw.get(k) for k in ("imports", "uses", "packages", "files", "commands", "markers")),
                            lib.id)
            for k in raw:
                self.assertIn(k, ("id", "title", "imports", "uses", "packages", "replace", "files", "commands",
                                  "markers", "cpu", "standin", "gpu"), lib.id)
        for want in ("cupy", "numba-cuda", "pycuda", "dali", "tensorrt", "onnxruntime-gpu", "xformers", "flash-attn",
                     "bitsandbytes", "triton", "apex", "deepspeed", "vllm", "cudf", "cuml", "jax-cuda",
                     "tensorflow-gpu", "torch-cuda-extension", "mmcv-ops", "faiss-gpu"):
            self.assertIn(want, ids)

    def test_no_app_names(self):
        # Libraries only: the table names no application.
        text = (ROOT / "pogoro" / "cuda_libs.json").read_text().lower()
        self.assertNotIn("lightning", text)


class Detect(unittest.TestCase):
    def ids(self, *a, **kw):
        return {lib.id: lib for lib in cuda_libs.detect(*a, **kw)}

    def test_imports_packages_files_commands_and_calls(self):
        got = self.ids("python run.py", {
            "run.py": "import cupy as cp\nfrom numba import cuda\nfrom nvidia.dali import fn\nimport pycuda.autoinit\n",
            "k/add.cu": "__global__ void add() {}",
            "requirements.txt": "onnxruntime-gpu==1.20  # inference\n-r other.txt\n"}, ["jax[cuda12]"])
        self.assertEqual(set(got), {"cupy", "numba-cuda", "dali", "pycuda", "torch-cuda-extension",
                                    "onnxruntime-gpu", "jax-cuda"})
        self.assertEqual(got["cupy"].found, ("import cupy",))
        self.assertEqual(got["torch-cuda-extension"].found, ("file add.cu",))
        self.assertEqual(got["onnxruntime-gpu"].found, ("package onnxruntime-gpu",))
        self.assertTrue(all(lib.cuda for lib in got.values()))
        self.assertIn("tensorrt", self.ids("trtexec --onnx=m.onnx --saveEngine=m.engine"))
        self.assertIn("tensorrt", self.ids("python run.py", ["models/m.engine"]))
        self.assertIn("vllm", self.ids(["vllm", "serve", "m"]))

    def test_library_that_also_runs_on_cpus_is_not_cuda(self):
        got = self.ids("python a.py", {"a.py": "import tensorflow as tf\nimport onnxruntime\n"})
        self.assertEqual({k: v.cuda for k, v in got.items()}, {"onnxruntime-gpu": False, "tensorflow-gpu": False})
        got = self.ids("python a.py", {"a.py": "import onnxruntime as o\no.InferenceSession('m', providers=['CUDAExecutionProvider'])"})
        self.assertTrue(got["onnxruntime-gpu"].cuda)
        self.assertEqual(self.ids("python a.py", {"a.py": "import numpy\nimport torch\n"}), {})

    def test_command_line_python_and_notebooks(self):
        self.assertIn("xformers", self.ids("python -c 'import xformers.ops as x'"))
        nb = json.dumps({"cells": [{"cell_type": "code", "source": ["import flash_attn\n", "x = 1\n"]},
                                   {"cell_type": "markdown", "source": "import tensorrt"}]})
        self.assertEqual(set(self.ids("jupyter nbconvert --execute a.ipynb", {"a.ipynb": nb})), {"flash-attn"})

    def test_reads_paths_with_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(cuda_libs.MAX_TEXTS + 4):
                p = pathlib.Path(tmp, f"m{i:02d}.py")
                p.write_text("import cupy\n" if i == cuda_libs.MAX_TEXTS + 2 else "x = 1\n")
                paths.append(str(p))
            big = pathlib.Path(tmp, "a_big.py")
            big.write_text("#" * cuda_libs.MAX_TEXT_BYTES + "\nimport pycuda\n")
            self.assertEqual(cuda_libs.detect("python a.py", [str(big)] + paths), [])
            self.assertEqual([l.id for l in cuda_libs.detect("python a.py", paths[-3:])], ["cupy"])

    def test_gpu_spellings(self):
        for spec, want in (("cupy==13.3", "cupy-cuda12x==13.3"), ("cupy-cuda11x", "cupy-cuda12x"),
                           ("onnxruntime>=1.18", "onnxruntime-gpu>=1.18"), ("jax", "jax[cuda12]"),
                           ("jax[cuda12]==0.4.30", "jax[cuda12]==0.4.30"), ("tensorflow==2.17", "tensorflow[and-cuda]==2.17"),
                           ("nvidia-dali", "nvidia-dali-cuda120"), ("faiss-cpu", "faiss-gpu-cu12"),
                           ("numpy==2.1", "numpy==2.1"), ("torch", "torch")):
            self.assertEqual(cuda_libs.gpu_spec(spec), want, spec)


class Packages(unittest.TestCase):
    def test_runtime_image_gets_missing_libraries_with_their_index(self):
        libs = cuda_libs.detect("python v.py", {"v.py": "import cupy\nimport triton\nfrom nvidia.dali import fn\n"})
        ps = gpu_setup.package_set(PYTORCH, ["opencv-python-headless"], libs, known_image=True)
        self.assertEqual(ps.packages, ("opencv-python-headless", "cupy-cuda12x", "nvidia-dali-cuda120"))
        self.assertEqual(ps.index_urls, ("https://pypi.nvidia.com",))
        self.assertIn("pypi.nvidia.com", ps.hosts)
        # Your own image is assumed to have what it imports.
        self.assertIsNone(gpu_setup.package_set("me/img:1", None, libs, known_image=False))
        self.assertIsNone(gpu_setup.package_set(PYTORCH, None, cuda_libs.detect("python -c 'import triton'"),
                                                known_image=True))
        # A library you list keeps your spelling, in its CUDA build.
        ps2 = gpu_setup.package_set(PYTORCH, ["cupy==13.3"], libs, known_image=True)
        self.assertEqual(ps2.packages, ("cupy-cuda12x==13.3", "nvidia-dali-cuda120"))
        self.assertNotEqual(ps.key, ps2.key)
        self.assertEqual(ps.key, gpu_setup.package_set(PYTORCH, ["opencv-python-headless"], libs, known_image=True).key)

    def test_setup_job_and_gpu_job(self):
        ps = gpu_setup.package_set(PYTORCH, ["flash-attn"], cuda_libs.detect("x", None, ["flash-attn"]),
                                   known_image=True)
        setup = gpu_setup.setup_job(ps, "p1")
        self.assertEqual((setup["image"], setup["network"], setup["arch"], setup["project_id"]),
                         (PYTORCH, "egress-allowlist", "amd64", "p1"))
        self.assertIn("github.com", setup["egress_allow"])
        self.assertIn("--no-build-isolation", setup["command"][2])
        self.assertEqual([o["artifact"] for o in setup["outputs"]], list(ps.artifacts))
        body = gpu_setup.add_packages({"image": PYTORCH, "class": "gpu.s", "command": ["python", "it's.py"],
                                       "inputs": [{"artifact": "data", "path": "/work/in/d"}]}, ps, "p1", "j0")
        self.assertEqual(body["after"], ["j0"])
        self.assertEqual([i["path"] for i in body["inputs"]], ["/work/in/d"] + list(gpu_setup.PARTS))
        self.assertTrue(body["command"][2].startswith(gpu_setup.UNPACK_PREFIX))
        self.assertTrue(body["command"][2].endswith("exec 'python' 'it'\"'\"'s.py'"))

    @unittest.skipIf(BSDTAR, "bsdtar (macOS) accepts an empty archive; jobs run GNU tar on Linux")
    def test_setup_and_prefix_in_a_real_shell(self):
        """Install a local wheel the way the setup job does, then unpack it the
        way the GPU job does and import it."""
        with tempfile.TemporaryDirectory() as tmp:
            t = pathlib.Path(tmp)
            whl = make_wheel(t)
            (t / "bin").mkdir()
            os.symlink(sys.executable, t / "bin" / "python")
            env = dict(os.environ, PATH=f"{t / 'bin'}:{os.environ['PATH']}", PIP_NO_INDEX="1")
            env.pop("PYTHONPATH", None)
            ps = gpu_setup.PackageSet(image="local", arch="amd64", packages=(str(whl),))
            line = gpu_setup.setup_command(ps).replace(gpu_setup.PKGS_DIR, str(t / "pkgs")).replace(
                "/work/out", str(t / "out"))
            out = subprocess.run(["sh", "-c", line], env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr[-3000:])
            self.assertEqual(sorted(os.listdir(t / "out")), ["part0", "part1"])
            self.assertIn("packages ready", out.stderr)
            prefix = gpu_setup.UNPACK_PREFIX.replace(gpu_setup.PKGS_DIR, str(t / "unpacked"))
            for i, p in enumerate(gpu_setup.PARTS):
                prefix = prefix.replace(p, str(t / "out" / f"part{i}"))
            libcuda = t / "drv"
            libcuda.mkdir()
            (libcuda / "libcuda.so.1").write_text("")
            run = prefix + "python -c 'import os, pgrdemo; print(pgrdemo.VALUE); print(os.environ[\"LD_LIBRARY_PATH\"])'"
            out = subprocess.run(["sh", "-c", run], env=dict(env, LD_LIBRARY_PATH=str(libcuda)), capture_output=True,
                                 text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            value, ld = out.stdout.split()
            self.assertEqual(value, "42")
            self.assertEqual(ld.split(":")[0], str(libcuda))  # the driver's directory stays first
            self.assertTrue(ld.split(":")[1].endswith("nvidia/fakelib/lib"), ld)
            # A pack over the limit is refused with a clear reason.
            big = line.replace(str(gpu_setup.TOTAL_BYTES), "10")
            out = subprocess.run(["sh", "-c", big], env=env, capture_output=True, text=True, timeout=300)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("over the 512 MiB a job can take in", out.stderr)
            # Missing parts stop the job before the command runs.
            out = subprocess.run(["sh", "-c", prefix + "echo ran"], env=env, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(out.returncode, 0)
            self.assertNotIn("ran", out.stdout)
            self.assertIn("could not be unpacked", out.stderr)


def make_wheel(directory: pathlib.Path) -> pathlib.Path:
    files = {"pgrdemo/__init__.py": b"VALUE = 42\n", "nvidia/fakelib/lib/libfake.so": b"",
             "pgrdemo-1.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: pgrdemo\nVersion: 1.0\n",
             "pgrdemo-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    record = []
    path = directory / "pgrdemo-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
            digest = __import__("base64").urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            record.append(f"{name},sha256={digest},{len(data)}")
        record.append("pgrdemo-1.0.dist-info/RECORD,,")
        z.writestr("pgrdemo-1.0.dist-info/RECORD", "\n".join(record) + "\n")
    return path


JOB_SIZE = {"max_cpu": 16, "min_ram_mb": 128, "max_ram_mb": 65536, "ram_step_mb": 64,
            "cpu_price_per_hour_micros": 20000, "ram_price_per_gb_hour_micros": 5000, "tick_seconds": 30,
            "currency": "USD"}
GPU = [{"name": "gpu.s", "price_per_tick_micros": 1667}]


class Fake(BaseHTTPRequestHandler):
    state = {}
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _send(self, code, obj, headers=None):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        st, path = self.state, self.path.split("?")[0]
        if path == "/v1/job-size":
            return self._send(200, {**JOB_SIZE, **({"gpu_classes": GPU} if st.get("gpu") else {})})
        if path == "/v1/projects":
            return self._send(200, {"projects": [{"id": "proj-1", "name": "default"}]})
        if path == "/v1/artifacts":
            return self._send(200, {"artifacts": [{"id": f"a-{n}", "name": n, "version": "v1", "project_id": "proj-1"}
                                                  for n in st.get("artifacts", {})]})
        if path.startswith("/v1/artifacts/") and path.endswith("/get"):
            name = path.split("/")[3][2:]
            return self._send(200, {"url": f"http://127.0.0.1:{self.server.server_port}/blob/{name}"})
        if path.startswith("/blob/"):
            st.setdefault("ranges", []).append(self.headers.get("Range"))
            code = st.get("artifacts", {}).get(path[len("/blob/"):], 404)
            self.send_response(code)
            self.send_header("Content-Length", "1" if code == 206 else "0")
            self.end_headers()
            if code == 206:
                self.wfile.write(b"x")
            return None
        if path.startswith("/v1/jobs/") and "/logs" in path:
            jid = path.split("/")[3]
            after = int(self.path.split("after_seq=")[1].split("&")[0])
            text = "pogoro: the packages take 900 MiB packed\n" if jid == "j1" else f"out {jid}\n"
            return self._send(200, {"chunks": [{"seq": 1, "text": text}] if after < 1 else [], "next_seq": 1})
        if path.startswith("/v1/jobs/"):
            jid = path.split("/")[3]
            status = st.get("status", {}).get(jid, "succeeded")
            return self._send(200, {"id": jid, "status": status, "image": "i",
                                    "exit_code": 0 if status == "succeeded" else 1})
        self._send(404, {"error": {"code": "not_found", "message": "no"}})

    def do_PUT(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        body = json.loads(raw) if raw else {}
        st = self.state
        if self.path == "/v1/artifacts":
            return self._send(201, {"id": "up-1", "put_url": f"http://127.0.0.1:{self.server.server_port}/put",
                                    "headers": {}})
        if self.path.endswith("/complete"):
            return self._send(200, {})
        if self.path.endswith("/cancel"):
            st.setdefault("cancelled", []).append(self.path.split("/")[3])
            return self._send(202, {})
        with self.lock:
            st.setdefault("posts", []).append(body)
            st.setdefault("raws", []).append(raw)
            key = self.headers.get("Idempotency-Key")
            st.setdefault("keys", []).append(key)
            refuse = st.get("refuse")
            got = refuse(body) if refuse else None
            if got:
                return self._send(got[0], {"error": got[1]})
            made = st.setdefault("made", {})
            if key in made:  # the server hashes the raw bytes: a replay only for the same bytes
                if made[key][0] != raw:
                    return self._send(422, {"error": {"code": "idempotency_key_reused", "message": "reused"}})
                return self._send(200, {"id": made[key][1], "status": "queued", "image": body.get("image", "")},
                                  {"Idempotent-Replayed": "true"})
            jid = f"j{len(st['posts'])}"
            made[key] = (raw, jid)
        self._send(201, {"id": jid, "status": "queued", "image": body.get("image", "")})


def REFUSE_GPU(b):
    return (403, {"code": "identity_required", "message": "GPU classes need a verified account"}) if b.get("class") else None


class Run(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.c = Client(f"http://127.0.0.1:{cls.srv.server_port}", "k", sleep=lambda s: None, max_retries=0)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Fake.state.clear()
        self.c._setups = _Setups()  # each test starts with no setup job in flight

    def posts(self):
        return Fake.state.get("posts", [])

    def test_cpu_job_with_a_gpu_only_library_is_refused_before_submit(self):
        for kw in ({"emulate_gpu": True}, {"gpu_enabled": True}):
            with self.assertRaises(PogoroError) as cm:
                self.c.run("python a.py", sources={"a.py": "import pycuda.autoinit\n"}, **kw)
            self.assertEqual(cm.exception.code, "gpu_required")
            self.assertIn("PyCUDA (import pycuda)", cm.exception.message)
            self.assertIn("gpu=True", cm.exception.message)
        with self.assertRaises(PogoroError):
            self.c.run("trtexec --loadEngine=m.engine", emulate_gpu=True)
        with self.assertRaises(PogoroError):
            self.c.run("python a.py", resources="auto", emulate_gpu=True, on_estimate=lambda p: True,
                       packages=["vllm"])
        self.assertEqual(self.posts(), [])
        # A stand-in or a library that runs on CPUs is fine.
        self.c.run("python a.py", emulate_gpu=True, sources={"a.py": "import cupy\nimport tensorflow\n"})
        self.assertEqual(len(self.posts()), 1)

    def test_refused_gpu_does_not_fall_back_to_a_crash(self):
        Fake.state.update(gpu=True, refuse=REFUSE_GPU)
        with self.assertRaises(PogoroError) as cm:
            self.c.run("python a.py", gpu_enabled=True, sources={"a.py": "import tensorrt\n"})
        self.assertEqual(cm.exception.code, "gpu_required")
        self.assertIn("refused", cm.exception.message)
        # No CPU job is sent, and the setup job (TensorRT for the GPU job) is
        # never cancelled: its package cache is reused.
        self.assertEqual([p.get("class") for p in self.posts()], [None, "gpu.s"])
        self.assertNotIn("cancelled", Fake.state)

    def test_gpu_job_with_packages_gets_a_setup_job_then_reuses_it(self):
        job = self.c.run("python v.py", gpu=True, packages=["onnxruntime"],
                         sources={"v.py": "import cupy\nimport onnxruntime\n"})
        setup, gpu = self.posts()
        self.assertEqual(job.setup_job, "j1")
        self.assertEqual((setup["image"], setup["network"], setup["project_id"]), (PYTORCH, "egress-allowlist", "proj-1"))
        self.assertNotIn("class", setup)
        self.assertIn("'onnxruntime-gpu' 'cupy-cuda12x'", setup["command"][2])
        self.assertEqual(gpu["class"], "gpu.s")
        self.assertEqual(gpu["after"], ["j1"])
        self.assertNotIn("network", gpu)
        self.assertEqual([i["artifact"] for i in gpu["inputs"]], [o["artifact"] for o in setup["outputs"]])
        self.assertTrue(gpu["command"][2].startswith(gpu_setup.UNPACK_PREFIX))
        # Written before: no setup job, no wait.
        Fake.state["posts"] = []
        Fake.state["artifacts"] = {o["artifact"]: 206 for o in setup["outputs"]}
        Fake.state["artifacts"][setup["outputs"][1]["artifact"]] = 416  # the empty second part
        job = self.c.run("python v.py", gpu=True, packages=["onnxruntime"],
                         sources={"v.py": "import cupy\nimport onnxruntime\n"})
        (gpu2,) = self.posts()
        self.assertEqual(job.setup_job, "")
        self.assertNotIn("after", gpu2)
        self.assertEqual(gpu2["inputs"], gpu["inputs"])
        self.assertEqual(Fake.state["ranges"], ["bytes=0-0", "bytes=0-0"])
        # Listed but never written: set up again. The setup job "succeeded" (as
        # this fake reads it) but its packages are gone, so it is dead: :2.
        Fake.state["posts"] = []
        Fake.state["keys"] = []
        Fake.state["artifacts"][setup["outputs"][0]["artifact"]] = 404
        self.c.run("python v.py", gpu=True, packages=["onnxruntime"], sources={"v.py": "import cupy\n"})
        self.assertEqual(len(self.posts()), 3)
        self.assertEqual(Fake.state["keys"][1], Fake.state["keys"][0] + ":2")

    def test_setup_job_key_comes_from_its_package_set(self):
        Fake.state["status"] = {"j1": "running"}
        job = self.c.run("python a.py", gpu=True, packages=["cupy"], idempotency_key="order-1")
        setup = self.posts()[0]
        canon = json.dumps(setup, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        want = "pgr-setup:" + hashlib.sha256(canon).hexdigest()
        self.assertEqual(Fake.state["raws"][0], canon)  # posted as the exact bytes its key is hashed from
        self.assertEqual(Fake.state["keys"], [want, "order-1"])
        self.assertEqual(gpu_setup_key(setup), want)
        self.assertEqual((gpu_setup_key(setup, 2), gpu_setup_key(setup, 3)), (want + ":2", want + ":3"))
        self.assertEqual(job.setup_job, "j1")
        # The caller's key plays no part: another key, item or client gets the same setup job.
        other = Client(self.c.base_url, "k", sleep=lambda s: None, max_retries=0)
        job2 = other.run("python b.py", gpu=True, packages=["cupy"], idempotency_key="order-2")
        self.assertEqual(Fake.state["keys"][2:], [want, "order-2"])
        self.assertEqual(job2.setup_job, "j1")

    def test_the_setup_key_of_the_shared_example(self):
        # The cross-SDK vector: tests/shared/gpu_setup.json's example setup body.
        ex = json.loads((SHARED / "gpu_setup.json").read_text())["example"]
        self.assertEqual(gpu_setup_key(ex["setup_job"]), SHARED_EXAMPLE_SETUP_KEY)

    def test_jobs_share_one_running_setup_job(self):
        Fake.state["status"] = {"j1": "running"}
        a = self.c.run("python a.py", gpu=True, packages=["cupy"])
        b = self.c.run("python b.py", gpu=True, packages=["cupy"])
        posts = self.posts()
        # The second call replays the same setup job under its package set's key.
        self.assertEqual([p.get("class") for p in posts], [None, "gpu.s", None, "gpu.s"])
        self.assertEqual(Fake.state["keys"][0], Fake.state["keys"][2])
        self.assertEqual((a.setup_job, b.setup_job), ("j1", "j1"))
        self.assertEqual(posts[3]["after"], ["j1"])

    def test_a_failed_setup_job_is_not_shared(self):
        Fake.state["status"] = {"j1": "running"}
        self.c.run("python a.py", gpu=True, packages=["cupy"])
        Fake.state["status"] = {"j1": "failed"}
        b = self.c.run("python b.py", gpu=True, packages=["cupy"])
        keys = Fake.state["keys"]
        self.assertEqual([p.get("class") for p in self.posts()], [None, "gpu.s", None, None, "gpu.s"])
        self.assertEqual((keys[2], keys[3]), (keys[0], keys[0] + ":2"))
        self.assertEqual(b.setup_job, "j4")
        self.assertNotIn("cancelled", Fake.state)

    def test_retry_after_a_key_limit_sends_the_same_body(self):
        tries = []

        def limit_once(b):
            if b.get("class") and not tries:
                tries.append(1)
                return 429, {"code": "key_limit_reached", "message": "busy", "limit": "concurrent_jobs"}
            return None
        Fake.state.update(refuse=limit_once, status={"j1": "running"})
        (r,) = self.c.run_many([{"command": "python a.py", "idempotency_key": "item-1"}], gpu=True,
                               packages=["cupy"], timeout=5)
        setup1, gpu1, setup2, gpu2 = self.posts()
        self.assertEqual((setup1, gpu1), (setup2, gpu2))
        keys = Fake.state["keys"]
        self.assertEqual(keys, [keys[0], "item-1", keys[0], "item-1"])
        self.assertNotIn("cancelled", Fake.state)

    def test_a_cpu_fallback_never_cancels_the_setup_job(self):
        Fake.state.update(gpu=True, refuse=REFUSE_GPU)
        job = self.c.run("python a.py", gpu_enabled=True, packages=["cupy"], idempotency_key="order-2")
        self.assertTrue(job.fallback)
        self.assertNotIn("cancelled", Fake.state)
        keys = Fake.state["keys"]
        self.assertEqual(keys[1:], ["order-2", "order-2"])
        self.assertTrue(keys[0].startswith("pgr-setup:"))

    def test_gpu_job_without_packages_is_unchanged(self):
        self.c.run("python t.py", gpu=True)
        (body,) = self.posts()
        self.assertEqual(body["command"], ["sh", "-c", "python t.py"])
        self.assertNotIn("inputs", body)

    def test_cuda_runtime_cannot_take_packages(self):
        with self.assertRaises(ValueError):
            self.c.run("./bench", runtime="cuda", packages=["cupy"])

    def test_gpu_enabled_with_packages_tries_the_gpu(self):
        Fake.state.update(gpu=True, status={"j1": "running"})
        job = self.c.run("python a.py", gpu_enabled=True, packages=["cupy"])
        setup, gpu = self.posts()
        self.assertEqual((gpu["class"], job.fallback, job.setup_job), ("gpu.s", "", "j1"))
        # Refused: the job runs on CPUs, installing its packages itself; the
        # setup job (replayed by its package set's key) is not cancelled.
        Fake.state.update(posts=[], refuse=REFUSE_GPU)
        job = self.c.run("python a.py", gpu_enabled=True, packages=["cupy"])
        setup, gpu, cpu = self.posts()
        self.assertNotIn("cancelled", Fake.state)
        self.assertIn("'cupy'", cpu["command"][2])
        self.assertIn("PGR_ACCEL_SHIM", cpu["env"])
        self.assertIn("refused", job.fallback)

    def test_auto_picks_a_gpu_for_a_cuda_library_and_installs_it(self):
        Fake.state["gpu"] = True
        job = self.c.run("python v.py", resources="auto", gpu_enabled=True, on_estimate=lambda p: True,
                         sources={"v.py": "from nvidia.dali import pipeline_def\n"})
        setup, gpu = self.posts()
        self.assertEqual((gpu["class"], gpu["image"]), ("gpu.s", PYTORCH))
        self.assertIn("nvidia-dali-cuda120", setup["command"][2])
        self.assertIn("https://pypi.nvidia.com", setup["command"][2])
        self.assertEqual(job.setup_job, "j1")

    def test_invoke_shows_why_the_setup_failed(self):
        Fake.state["status"] = {"j1": "failed", "j2": "failed"}
        r = self.c.invoke("python v.py", gpu=True, packages=["tensorflow"], timeout=5)
        self.assertFalse(r.ok)
        self.assertEqual(r.job.setup_job, "j1")
        self.assertTrue(r.output.startswith("pogoro: the setup job j1"), r.output)
        self.assertIn("900 MiB", r.output)


    def test_remote_gpu_function_gets_its_packages(self):
        from pogoro.remote import _Call
        call = _Call(self.c, "proj-1", uses_cupy, (2,), {}, {"gpu": True, "packages": ["scipy"],
                                                             "serializer": "source"})
        call.start()
        setup, gpu = self.posts()
        self.assertIn("'scipy' 'cupy-cuda12x'", setup["command"][2])
        self.assertEqual((gpu["class"], gpu["after"], call.setup_job), ("gpu.s", ["j1"], "j1"))
        self.assertEqual([i["path"] for i in gpu["inputs"]], ["/work/in/payload.json"] + list(gpu_setup.PARTS))
        self.assertEqual(gpu["outputs"][0]["path"], "/work/out/result.json")

    def test_remote_cpu_function_with_a_gpu_only_library_is_refused(self):
        from pogoro.remote import _Call
        with self.assertRaises(PogoroError) as cm:
            _Call(self.c, "proj-1", uses_pycuda, (), {}, {"emulate_gpu": True, "serializer": "source"})
        self.assertEqual(cm.exception.code, "gpu_required")
        self.assertEqual(self.posts(), [])


def uses_cupy(x):
    import cupy
    return int(cupy.asarray([x]).sum())


def uses_pycuda():
    import pycuda.autoinit  # noqa: F401
    return 1


class Auto(unittest.TestCase):
    def test_table_libraries_pick_a_gpu(self):
        for cmd, texts in (("python v.py", {"v.py": "import nvidia.dali.fn as fn"}),
                           ("python s.py", {"s.py": "from xformers.ops import memory_efficient_attention"})):
            p = auto.infer(cmd, texts=texts, gpu_classes=GPU, bounds=JOB_SIZE)
            self.assertEqual((p.job_class, p.reasons), ("gpu.s", ["gpu"]), cmd)
        p = auto.infer("python s.py", texts={"s.py": "import tensorflow"}, gpu_classes=GPU, bounds=JOB_SIZE)
        self.assertEqual(p.job_class, "")


# -- the stand-ins, with the real libraries where they are installed ---------------

def run_py(test, code, env=None, timeout=600):
    e = dict(os.environ, PYTHONPATH=str(ROOT), **(env or {}))
    e.pop("CUDA_VISIBLE_DEVICES", None)
    out = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, timeout=timeout)
    test.assertEqual(out.returncode, 0, out.stderr[-4000:])
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""


HEAD = "import pogoro.accel as a\na.enable(threads=1)\n"


@unittest.skipIf(os.path.exists("/dev/nvidiactl"), "this machine has a CUDA GPU: no stand-ins")
class Standins(unittest.TestCase):
    @unittest.skipUnless(has("numpy"), "numpy is not installed")
    def test_cupy_is_numpy(self):
        self.assertEqual(run_py(self, HEAD + """
import cupy as cp, numpy as np
x = cp.arange(6, dtype=cp.float32).reshape(2, 3)
assert isinstance(x, cp.ndarray) and isinstance((x * 2).sum(axis=0), cp.ndarray)
s = x.sum(); assert s.get() == 15 and type(cp.asnumpy(x)) is np.ndarray and x[0, 1].get() == 1
assert cp.get_array_module(x) is cp and cp.get_array_module(np.ones(1)) is np
assert isinstance(cp.random.rand(3), cp.ndarray) and isinstance(cp.linalg.qr(cp.eye(2))[0], cp.ndarray)
assert cp.cuda.runtime.getDeviceCount() == 1 and cp.cuda.is_available()
with cp.cuda.Device(0):
    cp.cuda.Stream.null.synchronize()
cp.get_default_memory_pool().free_all_blocks()
try:
    cp.RawKernel("extern C", "k")
    raise SystemExit("no error")
except RuntimeError as e:
    assert "gpu=True" in str(e)
assert a.status()["standins"] == ["cupy"]
print("ok")
"""), "ok")

    @unittest.skipUnless(has("numpy", "scipy"), "scipy is not installed")
    def test_cupyx_scipy_is_scipy(self):
        self.assertEqual(run_py(self, HEAD + """
import cupy as cp
from cupyx.scipy import ndimage
import cupyx
out = ndimage.gaussian_filter(cp.ones((4, 4)), 1)
assert isinstance(out, cp.ndarray) and abs(float(out.get().mean()) - 1) < 1e-6
print("ok")
"""), "ok")

    @unittest.skipUnless(has("numba"), "numba is not installed")
    def test_numba_cuda_kernels_run_in_the_simulator(self):
        self.assertEqual(run_py(self, HEAD + """
import numpy as np
from numba import cuda
@cuda.jit
def twice(x, out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = x[i] * 2
d = cuda.to_device(np.arange(4.0)); o = cuda.device_array(4)
twice[1, 4](d, o)
print(list(o.copy_to_host()))
"""), "[np.float64(0.0), np.float64(2.0), np.float64(4.0), np.float64(6.0)]")

    @unittest.skipUnless(has("onnxruntime", "onnx", "numpy"), "onnxruntime is not installed")
    def test_onnxruntime_drops_the_cuda_providers(self):
        self.assertEqual(run_py(self, HEAD + """
import tempfile, numpy as np, onnx, onnx.helper as h, onnxruntime as ort
g = h.make_graph([h.make_node("Relu", ["x"], ["y"])], "g", [h.make_tensor_value_info("x", 1, [2])],
                 [h.make_tensor_value_info("y", 1, [2])])
m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)]); m.ir_version = 8
p = tempfile.mktemp(suffix=".onnx"); onnx.save(m, p)
s = ort.InferenceSession(p, providers=[("CUDAExecutionProvider", {"device_id": 0}), "TensorrtExecutionProvider"])
assert s.get_providers() == ["CPUExecutionProvider"], s.get_providers()
print(s.run(None, {"x": np.array([-1, 2], np.float32)})[0].tolist())
"""), "[0.0, 2.0]")

    @unittest.skipUnless(has("torch"), "torch is not installed")
    def test_flash_attn_and_xformers_are_sdpa(self):
        self.assertEqual(run_py(self, HEAD + """
import torch
from flash_attn import flash_attn_func, flash_attn_varlen_func
import xformers.ops as xops
def ref(q, k, v, causal=False):
    B, Sq, H, D = q.shape; Sk = k.shape[1]
    k = k.repeat_interleave(H // k.shape[2], 2); v = v.repeat_interleave(H // v.shape[2], 2)
    s = torch.einsum("bqhd,bkhd->bhqk", q, k) / D ** 0.5
    if causal:
        i = torch.arange(Sq)[:, None] + Sk - Sq; j = torch.arange(Sk)[None]
        s = s.masked_fill(j > i, float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", s.softmax(-1), v)
q, k, v = torch.randn(2, 5, 4, 8), torch.randn(2, 7, 2, 8), torch.randn(2, 7, 2, 8)
for c in (False, True):
    assert torch.allclose(flash_attn_func(q, k, v, causal=c), ref(q, k, v, c), atol=1e-5)
x = torch.randn(8, 4, 8); cu = torch.tensor([0, 3, 8], dtype=torch.int32)
o = flash_attn_varlen_func(x, x, x, cu, cu, 5, 5, causal=True)
assert torch.allclose(o[3:], ref(x[None, 3:], x[None, 3:], x[None, 3:], True)[0], atol=1e-5)
q = torch.randn(2, 5, 4, 8)
assert torch.allclose(xops.memory_efficient_attention(q, q, q, attn_bias=xops.LowerTriangularMask()), ref(q, q, q, True), atol=1e-5)
print(sorted(a.status()["standins"]))
"""), "['flash_attn', 'xformers']")

    @unittest.skipUnless(has("torch", "triton"), "triton is not installed")
    def test_triton_kernels_run_in_the_interpreter(self):
        self.assertEqual(run_py(self, HEAD + """
import torch, triton, triton.language as tl
@triton.jit
def k(x_ptr, y_ptr, n, B: tl.constexpr):
    o = tl.program_id(0) * B + tl.arange(0, B); m = o < n
    tl.store(y_ptr + o, tl.load(x_ptr + o, mask=m) * 3, mask=m)
x = torch.arange(8.0, device="cuda"); y = torch.empty_like(x); k[(2,)](x, y, 8, B=4)
print(y.tolist())
"""), "[0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0]")

    @unittest.skipUnless(has("faiss", "numpy"), "faiss is not installed")
    def test_faiss_gpu_indexes_stay_on_the_cpu(self):
        self.assertEqual(run_py(self, HEAD + """
import faiss, numpy as np
res = faiss.StandardGpuResources(); res.setTempMemory(0)
idx = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(4)); idx.add(np.eye(4, dtype=np.float32))
assert faiss.GpuIndexFlatL2(res, 4).d == 4
print(idx.search(np.eye(4, dtype=np.float32)[2:3], 1)[1].tolist())
"""), "[[2]]")

    @unittest.skipUnless(has("pynvml"), "nvidia-ml-py is not installed")
    def test_nvml_describes_the_emulated_device(self):
        self.assertEqual(run_py(self, HEAD + """
import pynvml
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
assert pynvml.nvmlDeviceGetMemoryInfo(h).total > 0
print(pynvml.nvmlDeviceGetCount(), pynvml.nvmlDeviceGetName(h))
"""), "1 Pogoro CUDA fallback on CPU")

    @unittest.skipUnless(has("nvidia.dali", "numpy") and (has("av") or has("cv2")) and has("cv2"),
                         "DALI with PyAV or OpenCV is not installed")
    def test_dali_runs_on_the_cpu_with_a_cpu_video_reader(self):
        self.assertEqual(run_py(self, HEAD + """
import os, tempfile, numpy as np, cv2
d = tempfile.mkdtemp(); path = os.path.join(d, "v.mp4")
w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
for i in range(10):
    w.write(np.full((24, 32, 3), i * 20, np.uint8))
w.release()
from nvidia.dali import pipeline_def, fn, types
@pipeline_def(batch_size=2, num_threads=1, device_id=0)
def images():
    x = fn.external_source(source=lambda: [np.full((8, 8, 3), 100, np.uint8)] * 2, batch=True, device="gpu")
    return fn.crop_mirror_normalize(fn.resize(x.gpu(), resize_x=4, resize_y=4, device="gpu"), dtype=types.FLOAT,
                                    output_layout="CHW", mean=[0.0] * 3, std=[255.0] * 3)
p = images(); p.build(); (o,) = p.run()
assert o.as_array().shape == (2, 3, 4, 4)
@pipeline_def(batch_size=2, num_threads=1, device_id=0)
def video():
    frames, labels, nums = fn.readers.video(device="gpu", filenames=[path], labels=[7], sequence_length=4,
                                            step=3, name="r", enable_frame_num=True)
    return frames, labels, nums
v = video(); v.build()
assert v.reader_meta("r")["epoch_size"] == 3
f, l, n = v.run()
assert f.as_array().shape == (2, 4, 24, 32, 3) and f.as_array().dtype == np.uint8
assert l.as_array().ravel().tolist() == [7, 7] and n.as_array().ravel().tolist() == [0, 3]
from nvidia.dali.plugin.pytorch import DALIGenericIterator
v2 = video(); v2.build()
seen = sum(b[0]["frames"].shape[0] for b in DALIGenericIterator([v2], ["frames", "label", "n"], reader_name="r"))
print(seen)
"""), "4")

    @unittest.skipUnless(has("cv2", "numpy"), "OpenCV is not installed")
    def test_video_sequences_with_opencv(self):
        self.assertEqual(run_py(self, """
import os, sys, tempfile, numpy as np, cv2
sys.modules["av"] = None  # use OpenCV
from pogoro import accel
d = tempfile.mkdtemp(); path = os.path.join(d, "v.avi")
w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 5, (16, 8))
for i in range(7):
    w.write(np.full((8, 16, 3), i * 30, np.uint8))
w.release()
s = accel._VideoSequences([path], None, 3, step=2, stride=2)
frames, label, start, stamps = s.read(len(s) - 1)
print(len(s), frames.shape, label, start, [round(float(t), 1) for t in stamps])
"""), "2 (3, 8, 16, 3) 0 2 [0.4, 0.8, 1.2]")

    @unittest.skipUnless(has("jax"), "jax is not installed")
    def test_jax_runs_on_the_cpu(self):
        self.assertEqual(run_py(self, HEAD + """
import jax, jax.numpy as jnp
print(jax.devices()[0].platform, float(jnp.ones(3).sum()))
""", env={"JAX_PLATFORMS": "cuda"}), "cpu 3.0")

    @unittest.skipUnless(has("tensorflow"), "tensorflow is not installed")
    def test_tensorflow_gpu_placement_runs_on_the_cpu(self):
        self.assertEqual(run_py(self, HEAD + """
import tensorflow as tf
with tf.device("/GPU:0"):
    x = tf.ones((2, 2)) @ tf.ones((2, 2))
print(tf.config.list_physical_devices("GPU"), x.device.endswith("CPU:0"), float(tf.reduce_sum(x)))
"""), "[] True 8.0")

    @unittest.skipUnless(sys.platform.startswith("linux"), "JAX_PLATFORMS is set on Linux only (where jobs run)")
    def test_env_for_tensorflow_jax_and_restore(self):
        self.assertEqual(run_py(self, """
import os
os.environ.pop("JAX_PLATFORMS", None)
import pogoro.accel as a
a.enable(threads=1)
seen = [os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS", "NUMBA_ENABLE_CUDASIM", "TRITON_INTERPRET")]
a.disable()
print(seen, [os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS")])
"""), "['-1', 'cpu', '1', '1'] [None, None]")

    @unittest.skipIf(has("cupy"), "cupy is installed")
    def test_real_gpu_means_no_standins(self):
        self.assertEqual(run_py(self, """
import os
import pogoro.accel as a
a._gpu_present = lambda: True
a.enable(threads=1)
assert "CUDA_VISIBLE_DEVICES" not in os.environ
try:
    import cupy
except ImportError:
    print("no stand-in")
"""), "no stand-in")

    def test_nvidia_smi_in_a_fallback_job(self):
        cmd = [sys.executable, "-c", "import subprocess as s; "
               "print(s.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], "
               "capture_output=True, text=True).stdout.split(',')[0]); "
               "print(s.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip())"]
        _, argv, opts = build_job(cmd, image="local", emulate_gpu=True)
        env = dict(os.environ, **opts["env"])
        env.pop("CUDA_VISIBLE_DEVICES", None)
        with tempfile.TemporaryDirectory() as tmp:
            line = argv[2].replace(ACCEL_DIR, tmp + "/pgr-accel")
            out = subprocess.run(["sh", "-c", line], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        if any(os.access(os.path.join(d, "nvidia-smi"), os.X_OK) for d in os.environ["PATH"].split(":")):
            self.skipTest("this machine has its own nvidia-smi")
        self.assertEqual(out.stdout.splitlines(), ["Pogoro CUDA fallback on CPU",
                                                   "GPU 0: Pogoro CUDA fallback on CPU (UUID: GPU-pogoro-fallback)"])

    def test_no_smi_outside_a_job(self):
        self.assertEqual(run_py(self, HEAD + "import shutil; print(shutil.which('nvidia-smi'))"), "None")


if __name__ == "__main__":
    unittest.main()
