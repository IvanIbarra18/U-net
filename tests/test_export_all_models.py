"""ONNX export and Q/DQ for every architecture of models/ (the TensorRT parts are skipped without CUDA or TensorRT)."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import onnx
import torch
import torch.nn as nn
from onnx import numpy_helper

from quantization.bn_fold import fold_batchnorm
from quantization.export_onnx import ExportGroupNorm, ExportLinear, export_onnx, exportable
from quantization.int8 import compute_amax, quantize
from quantization.qdq_onnx import quantize_onnx
from tests.test_quantize_all_models import ARCHITECTURES, small_model

HAS_TRT = torch.cuda.is_available() and importlib.util.find_spec("tensorrt") is not None


class TinyTransformer(nn.Module):
    """Stride-2 conv + GroupNorm + a Linear layer + an activation x activation MatMul."""

    MIN_INPUT_SIZE = 16

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(3, 16, 7, stride=2, padding=3, bias=False)
        self.conv.weight.data.normal_(0, 1)
        self.gn = nn.GroupNorm(8, 16, eps=1e-6)
        self.linear = nn.Linear(16, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        y = self.gn(self.conv(x))
        b, c, h, w = y.shape
        tokens = self.linear(y.flatten(2).transpose(1, 2))
        attention = torch.softmax(tokens @ tokens.transpose(1, 2) / 4.0, dim=-1)
        tokens = attention @ tokens
        return self.head(tokens.transpose(1, 2).reshape(b, c, h, w))


class TestExportable(unittest.TestCase):
    def test_every_architecture_matches(self):
        x = torch.rand(1, 3, 67, 75)
        for name in ARCHITECTURES:
            model = fold_batchnorm(small_model(name))
            modes = ["convtranspose", "depth2space"] if name in ("modern", "nested") else ["convtranspose"]
            for upsample in modes:
                with self.subTest(model=name, upsample=upsample), torch.no_grad():
                    torch.testing.assert_close(exportable(model, upsample)(x), model(x), rtol=1e-4, atol=1e-5)

    def test_group_norm_and_linear_stand_ins(self):
        gn = nn.GroupNorm(4, 8, eps=1e-6)
        gn.weight.data.uniform_(0.5, 1.5)
        gn.bias.data.uniform_(-1, 1)
        x = torch.randn(2, 8, 9, 11) * 3 + 1
        torch.testing.assert_close(ExportGroupNorm(gn)(x), gn(x), rtol=1e-5, atol=1e-5)

        linear = nn.Linear(8, 5)
        tokens = torch.randn(2, 7, 8)
        stand_in = ExportLinear(linear)
        self.assertEqual(tuple(stand_in.weight_t.shape), (8, 5))
        torch.testing.assert_close(stand_in(tokens), linear(tokens), rtol=1e-5, atol=1e-6)

    def test_originals_unchanged(self):
        model = TinyTransformer().eval()
        exportable(model)
        self.assertIsInstance(model.gn, nn.GroupNorm)
        self.assertIsInstance(model.linear, nn.Linear)


class TestLinearQDQ(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model = TinyTransformer().eval()
        cls.fp32 = export_onnx(cls.model, Path(cls.tmp.name) / "tiny.onnx", n_channels=3)
        cls.int8 = Path(cls.tmp.name) / "tiny_int8.onnx"
        amax = {"conv": 1.0, "linear": 4.0, "head": 4.0}
        cls.report = quantize_onnx(cls.fp32, cls.int8, act_amax=amax)
        cls.graph = onnx.load(str(cls.int8)).graph

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_linear_named_and_quantized(self):
        layers = {entry["layer"]: entry for entry in self.report["layers"]}
        self.assertEqual(set(layers), {"conv", "linear", "head"})
        self.assertEqual(layers["linear"]["op"], "MatMul")
        self.assertEqual(layers["linear"]["weight_channels"], 16)  # one scale per output feature

    def test_activation_matmuls_stay_float(self):
        matmuls = [n for n in self.graph.node if n.op_type == "MatMul"]
        self.assertEqual(len(matmuls), 3)  # the Linear and the two attention products
        quantized = [n for n in matmuls if n.input[1].endswith(".weight_dq")]
        self.assertEqual(len(quantized), 1)

    def test_weight_codes_and_axis(self):
        initializers = {i.name: numpy_helper.to_array(i) for i in self.graph.initializer}
        codes = torch.from_numpy(initializers["linear.weight_int8"].astype("int64"))
        weight_t = self.model.linear.weight.detach().t()  # [in, out], as in the ONNX file
        expected, _ = quantize(weight_t, compute_amax(weight_t, axis=1))
        torch.testing.assert_close(codes, expected.long(), rtol=0, atol=0)
        dq = next(n for n in self.graph.node if n.name == "linear/weight_dequantize")
        self.assertEqual(next(a.i for a in dq.attribute if a.name == "axis"), 1)


@unittest.skipUnless(HAS_TRT, "needs CUDA and TensorRT")
class TestTensorRT(unittest.TestCase):
    def test_group_norm_after_stride_two_and_int8_linear(self):
        from quantization.trt_engine import TensorRTModel, get_engine, profile_from_sizes

        with tempfile.TemporaryDirectory() as tmp:
            model = TinyTransformer().eval()
            sizes = [(48, 64), (51, 37)]
            fp32 = export_onnx(model, Path(tmp) / "tiny.onnx", n_channels=3)
            engine = TensorRTModel(get_engine(fp32, profile_from_sizes(sizes), rebuild=True))
            model.cuda()
            for h, w in sizes:
                x = torch.rand(1, 3, h, w, device="cuda")
                with torch.no_grad():
                    # TensorRT's InstanceNormalization was wrong here (export_onnx.py).
                    torch.testing.assert_close(engine(x), model(x), rtol=1e-4, atol=1e-4)

            int8 = Path(tmp) / "tiny_int8.onnx"
            quantize_onnx(fp32, int8, act_amax={"conv": 1.0, "linear": 4.0, "head": 4.0})
            summary = TensorRTModel(get_engine(int8, profile_from_sizes(sizes), rebuild=True)).layer_summary()
            int8_layers = sum(n for kind, n in summary["compute_layers"].items() if ":Int8->" in kind)
            self.assertGreaterEqual(int8_layers, 2, summary)


if __name__ == "__main__":
    unittest.main()
