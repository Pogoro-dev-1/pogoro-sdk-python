"""pogoro.export: the provider choice always; a real export and run when torch,
onnx, onnxscript and onnxruntime are installed (skipped otherwise)."""

import importlib.util
import os
import sys
import tempfile
import unittest
from unittest import mock

from pogoro import export

HAVE = all(importlib.util.find_spec(m) for m in ("torch", "onnx", "onnxscript", "onnxruntime"))


class ProviderChoiceTest(unittest.TestCase):
    def test_openvino_first_then_cpu(self):
        self.assertEqual(export.pick_providers(["AzureExecutionProvider", export.CPU, export.OPENVINO]),
                         [export.OPENVINO, export.CPU])
        self.assertEqual(export.pick_providers([export.CPU]), [export.CPU])

    def test_prefer_replaces_the_order_and_cpu_stays_last(self):
        self.assertEqual(export.pick_providers([export.OPENVINO, export.CPU], [export.CPU]), [export.CPU])
        self.assertEqual(export.pick_providers([export.CPU], [export.OPENVINO]), [export.CPU])

    def test_no_cpu_provider(self):
        with self.assertRaises(export.ExportError):
            export.pick_providers(["CUDAExecutionProvider"])

    def test_missing_packages_give_a_clear_error(self):
        with mock.patch.dict(sys.modules, {"onnxruntime": None}):
            with self.assertRaises(export.ExportError) as cm:
                export.onnx_session("model.onnx")
            self.assertIn("pip install onnxruntime", str(cm.exception))
        with mock.patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(export.ExportError) as cm:
                export.to_onnx(object(), (), "m.onnx")
            self.assertIn("pip install torch", str(cm.exception))


@unittest.skipUnless(HAVE, "needs torch, onnx, onnxscript and onnxruntime")
class RealExportTest(unittest.TestCase):
    def test_export_and_run_match_torch(self):
        import numpy as np
        import torch

        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(),
                                    torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 5))
        with tempfile.TemporaryDirectory() as d:
            path = export.to_onnx(model, torch.randn(1, 3, 32, 32), os.path.join(d, "m.onnx"))
            session = export.onnx_session(path, threads=1)
            self.assertIn(session.get_providers()[0], (export.OPENVINO, export.CPU))
            self.assertEqual([i.name for i in session.get_inputs()], ["input"])
            x = torch.randn(4, 3, 32, 32)  # another batch size than the example
            got = session.run(None, {"input": x.numpy()})[0]
            with torch.no_grad():
                want = model(x).numpy()
            self.assertEqual(got.shape, (4, 5))
            np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-4)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            export.onnx_session("/nonexistent/model.onnx")


if __name__ == "__main__":
    unittest.main()
