#!/usr/bin/env python3
"""Write the files the Node and Rust SDKs and the CLI copy from this SDK:

* tests/shared/accel_shim.json and accel_shim.b64 from pogoro/accel.py (the
  CUDA fallback as jobs receive it),
* tests/shared/cuda_libs.json, a copy of pogoro/cuda_libs.json (the CUDA
  library table),
* tests/shared/gpu_setup.json (the GPU job's package prefix and setup job,
  with a worked example).

After changing pogoro/accel.py, pogoro/cuda_libs.json or pogoro/gpu_setup.py,
run this and copy the files into the other SDKs' tests/shared (Node also
src/, Rust src/).
"""
import hashlib
import json
import pathlib
import shutil
import sys

root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from pogoro import accel, cuda_libs, gpu_setup  # noqa: E402
from pogoro.runtimes import accel_shim  # noqa: E402

src = (root / "pogoro" / "accel.py").read_bytes()
shared = root / "tests" / "shared"
(shared / "accel_shim.b64").write_text(accel_shim() + "\n")
(shared / "accel_shim.json").write_text(json.dumps(
    {"version": accel.SHIM_VERSION, "sha256": hashlib.sha256(src).hexdigest(),
     "b64_sha256": hashlib.sha256(accel_shim().encode()).hexdigest()}, indent=2) + "\n")
shutil.copyfile(root / "pogoro" / "cuda_libs.json", shared / "cuda_libs.json")


def example():
    image = "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime"
    libs = cuda_libs.detect("python video.py", {"video.py": "import cupy\nfrom nvidia.dali import fn\n"},
                            ["onnxruntime==1.20"])
    ps = gpu_setup.package_set(image, ["onnxruntime==1.20"], libs, known_image=True)
    body = gpu_setup.add_packages({"image": image, "class": "gpu.s", "command": ["sh", "-c", "python video.py"]},
                                  ps, "proj-1", "job-setup")
    return {"image": image, "packages": ["onnxruntime==1.20"], "sources": {"video.py": "import cupy\nfrom nvidia.dali import fn\n"},
            "detected": [lib.id for lib in libs], "install": list(ps.packages), "index_urls": list(ps.index_urls),
            "key": ps.key, "artifacts": list(ps.artifacts), "setup_job": gpu_setup.setup_job(ps, "proj-1"),
            "gpu_job": body}


(shared / "gpu_setup.json").write_text(json.dumps({
    "note": "GPU job packages (pogoro/gpu_setup.py). Every SDK and the CLI must build the same setup job and prefix.",
    "layout": gpu_setup.LAYOUT, "pkgs_dir": gpu_setup.PKGS_DIR, "parts": list(gpu_setup.PARTS),
    "part_bytes": gpu_setup.PART_BYTES, "total_bytes": gpu_setup.TOTAL_BYTES,
    "artifact_prefix": gpu_setup.ARTIFACT_PREFIX, "unpack_prefix": gpu_setup.UNPACK_PREFIX,
    "example": example()}, indent=1) + "\n")
print("wrote", ", ".join(str(shared / n) for n in ("accel_shim.b64", "accel_shim.json", "cuda_libs.json",
                                                   "gpu_setup.json")))
