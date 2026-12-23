"""scripts/sdk-release.py: the sdist is reproducible and `make publish` uploads only the pinned build."""
import contextlib
import gzip
import hashlib
import importlib.util
import io
import json
import re
import shutil
import struct
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EPOCH = 1767225600


def load_release():
    spec = importlib.util.spec_from_file_location("sdk_release", ROOT / "scripts" / "sdk-release.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


release = load_release()

FILES = {
    "pogoro-9.9.9/PKG-INFO": (b"Metadata-Version: 2.4\nName: pogoro\n", 0o664),
    "pogoro-9.9.9/pogoro/__init__.py": (b"x = 1\n", 0o600),
    "pogoro-9.9.9/scripts/run.py": (b"#!/usr/bin/env python3\n", 0o775),
}


def make_sdist(path, mtime, uid, gzip_mtime, reverse=False):
    """An sdist like setuptools writes: owner, file and clock times vary per build."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tar:
        names = ["pogoro-9.9.9", "pogoro-9.9.9/pogoro", "pogoro-9.9.9/scripts"] + sorted(FILES)
        for name in sorted(names, reverse=reverse):
            info = tarfile.TarInfo(name)
            info.mtime, info.uid, info.gid, info.uname, info.gname = mtime, uid, uid, "dev", "staff"
            if name in FILES:
                data, info.mode = FILES[name]
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                info.type, info.mode = tarfile.DIRTYPE, 0o775
                tar.addfile(info)
    with open(path, "wb") as f, gzip.GzipFile(filename=path.name[:-3], mode="wb", fileobj=f,
                                               mtime=gzip_mtime) as gz:
        gz.write(buf.getvalue())


class NormalizeSdistTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)

    def test_two_builds_of_the_same_source_give_the_same_bytes(self):
        a, b = self.dir / "a" / "pogoro-9.9.9.tar.gz", self.dir / "b" / "pogoro-9.9.9.tar.gz"
        a.parent.mkdir()
        b.parent.mkdir()
        make_sdist(a, mtime=1766442540, uid=501, gzip_mtime=1766442540)
        make_sdist(b, mtime=1766442840, uid=1000, gzip_mtime=1766442900, reverse=True)
        self.assertNotEqual(a.read_bytes(), b.read_bytes())
        release.normalize_sdist(a, EPOCH)
        release.normalize_sdist(b, EPOCH)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        # Normalizing again changes nothing.
        before = a.read_bytes()
        release.normalize_sdist(a, EPOCH)
        self.assertEqual(a.read_bytes(), before)

    def test_contents_are_kept_and_metadata_is_fixed(self):
        path = self.dir / "pogoro-9.9.9.tar.gz"
        make_sdist(path, mtime=1766442540, uid=501, gzip_mtime=1766442540, reverse=True)
        release.normalize_sdist(path, EPOCH)
        raw = path.read_bytes()
        # The gzip header: magic, deflate, no FNAME flag, MTIME = the epoch.
        self.assertEqual(raw[:4], b"\x1f\x8b\x08\x00")
        self.assertEqual(struct.unpack("<I", raw[4:8])[0], EPOCH)
        with tarfile.open(path, "r:gz") as tar:
            members = tar.getmembers()
            self.assertEqual([m.name for m in members], sorted(m.name for m in members))
            for m in members:
                self.assertEqual((m.mtime, m.uid, m.gid, m.uname, m.gname), (EPOCH, 0, 0, "", ""), m.name)
                self.assertEqual(m.pax_headers, {}, m.name)
                if m.isdir():
                    self.assertEqual(m.mode, 0o755, m.name)
            files = {m.name: (tar.extractfile(m).read(), m.mode) for m in members if m.isfile()}
        self.assertEqual(files, {
            "pogoro-9.9.9/PKG-INFO": (FILES["pogoro-9.9.9/PKG-INFO"][0], 0o644),
            "pogoro-9.9.9/pogoro/__init__.py": (FILES["pogoro-9.9.9/pogoro/__init__.py"][0], 0o644),
            "pogoro-9.9.9/scripts/run.py": (FILES["pogoro-9.9.9/scripts/run.py"][0], 0o755),
        })

    def test_links_are_refused(self):
        path = self.dir / "pogoro-9.9.9.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            info = tarfile.TarInfo("pogoro-9.9.9/link")
            info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(info)
        with self.assertRaises(SystemExit):
            release.normalize_sdist(path, EPOCH)


class CheckTest(unittest.TestCase):
    """`make publish` uploads dist/ only when it is the build marketplace/ pins."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.dist, self.out = self.dir / "dist", self.dir / "marketplace"
        self.dist.mkdir()
        self.wheel = self.dist / "pogoro-9.9.9-py3-none-any.whl"
        self.sdist = self.dist / "pogoro-9.9.9.tar.gz"
        self.wheel.write_bytes(b"wheel")
        make_sdist(self.sdist, mtime=1766442540, uid=501, gzip_mtime=1766442540)
        release.normalize_sdist(self.sdist, EPOCH)
        with contextlib.redirect_stdout(io.StringIO()):
            release.pin(self.dist, self.out, "9.9.9")

    def check(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            release.check(self.dist, self.out, "9.9.9")
        return out.getvalue()

    def test_the_pinned_build_passes(self):
        self.assertIn(hashlib.sha256(self.sdist.read_bytes()).hexdigest(), self.check())
        reqs = (self.out / "requirements.txt").read_text()
        self.assertEqual(re.findall(r"sha256:([0-9a-f]{64})", reqs),
                         [hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.wheel, self.sdist)])
        manifest = json.loads((self.out / "pgr-tool.json").read_text())
        self.assertEqual(manifest["platforms"][0]["sha256"], hashlib.sha256(b"wheel").hexdigest())

    def test_a_rebuilt_sdist_is_refused(self):
        # A rebuild without normalizing: same contents, a new gzip time.
        make_sdist(self.sdist, mtime=1766442840, uid=501, gzip_mtime=1766442900)
        with self.assertRaises(SystemExit) as cm:
            self.check()
        self.assertIn("does not match", str(cm.exception))

    def test_a_rebuilt_wheel_is_refused(self):
        self.wheel.write_bytes(b"other wheel")
        with self.assertRaises(SystemExit):
            self.check()

    def test_a_stale_manifest_is_refused(self):
        manifest = json.loads((self.out / "pgr-tool.json").read_text())
        manifest["platforms"][0]["sha256"] = "0" * 64
        (self.out / "pgr-tool.json").write_text(json.dumps(manifest))
        with self.assertRaises(SystemExit):
            self.check()

    def test_other_files_in_dist_are_refused(self):
        (self.dist / "pogoro-9.9.8.tar.gz").write_bytes(b"old")
        with self.assertRaises(SystemExit) as cm:
            self.check()
        self.assertIn("pogoro-9.9.8.tar.gz", str(cm.exception))

    def test_a_missing_sdist_is_refused(self):
        self.sdist.unlink()
        with self.assertRaises(SystemExit):
            self.check()


class MakefileTest(unittest.TestCase):
    def setUp(self):
        self.makefile = (ROOT / "Makefile").read_text()

    def recipe(self, target):
        m = re.search(rf"^{target}:(.*)\n((?:\t.*\n)+)", self.makefile, re.M)
        assert m is not None, target
        return m.group(1).strip(), m.group(2)

    def test_publish_does_not_rebuild_and_checks_the_pins_first(self):
        prereqs, body = self.recipe("publish")
        self.assertEqual(prereqs, "")
        self.assertNotIn("-m build", body)
        upload = body.index("twine upload")
        self.assertLess(body.index("sdk-release.py --check"), upload)
        # `make dist` rewrites marketplace/, so --check alone would pass any
        # fresh build: the pins it reads must be the committed ones.
        self.assertLess(body.index("git diff --quiet HEAD -- marketplace/"), upload)

    def test_dist_normalizes_the_sdist_before_checking_and_pinning(self):
        _, body = self.recipe("dist")
        build = body.index("-m build")
        normalize = body.index("sdk-release.py --normalize")
        self.assertLess(build, normalize)
        self.assertLess(normalize, body.index("twine check"))
        self.assertLess(normalize, body.index("sdk-release.py $(DIST)"))


if __name__ == "__main__":
    unittest.main()
