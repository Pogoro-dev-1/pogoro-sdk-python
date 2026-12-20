"""Make the repository checkout importable for the stdlib unittest gate.

The gate discovers tests from this directory as top-level modules (without
installing the wheel first).  Installed users never execute this file.
"""
import pathlib
import sys
import unittest

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


class BootstrapTest(unittest.TestCase):
    def test_checkout_package_is_importable(self):
        import pogoro  # noqa: F401


if __name__ == "__main__":
    unittest.main()
