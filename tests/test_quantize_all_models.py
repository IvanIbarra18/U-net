"""The quantization tools on every architecture of models/ (not only UNetModern)."""

import unittest

import torch
import torch.nn as nn

from models import MODEL_NAMES, build_model
from models.transunet import StdConv2d
from quantization.bn_fold import fold_batchnorm
from quantization.formats import QuantSpec
from quantization.quantize_model import INT8_ACTIVATIONS, INT8_WEIGHTS, prepare_quantized_model, quantizable_layers

# The classic U-Net has no BatchNorm by default and valid convolutions; it is
# covered by its own shape, not by these tests.
ARCHITECTURES = [name for name in MODEL_NAMES if name != "classic"]


def small_model(name: str) -> nn.Module:
    torch.manual_seed(0)
    model = build_model(name, n_channels=3, base_channels=8)
    # Trained-like BatchNorm statistics, so that folding is not trivial.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
            module.weight.data.uniform_(0.5, 1.5)
            module.bias.data.uniform_(-0.2, 0.2)
    return model.eval()


def input_amax(model: nn.Module, x: torch.Tensor) -> dict:
    amax, handles = {}, []
    for name, module in quantizable_layers(model).items():
        def hook(_module, args, name=name):
            amax[name] = max(amax.get(name, 0.0), args[0].abs().max().item())
        handles.append(module.register_forward_pre_hook(hook))
    with torch.no_grad():
        model(x)
    for handle in handles:
        handle.remove()
    return amax


class TestQuantizeAllModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = torch.rand(1, 3, 67, 75)  # odd sizes on purpose
        cls.models = {name: small_model(name) for name in ARCHITECTURES}

    def test_fold_is_exact(self):
        for name, model in self.models.items():
            with self.subTest(model=name), torch.no_grad():
                folded = fold_batchnorm(model)
                torch.testing.assert_close(folded(self.x), model(self.x), rtol=1e-4, atol=1e-5)

    def test_preactivation_bn_and_weight_standardization(self):
        residual = fold_batchnorm(self.models["residual"])
        self.assertEqual(len(residual.unfolded_bn), 8)  # one per unit except the first
        self.assertTrue(all(name.endswith("residual.0") for name in residual.unfolded_bn))

        transunet = fold_batchnorm(self.models["transunet"])
        self.assertEqual(transunet.baked_std_conv_count, 52)
        self.assertFalse(any(isinstance(m, StdConv2d) for m in transunet.modules()))
        self.assertEqual(transunet.unfolded_bn, [])

    def test_other_models_still_reject_unfolded_bn(self):
        model = nn.Sequential(nn.ReLU(), nn.BatchNorm2d(3))
        with self.assertRaises(RuntimeError):
            fold_batchnorm(model)

    def test_inplace_falls_back_when_unsafe(self):
        # Writing over a tensor that another layer reads later would corrupt
        # the result; only UNetModern allows it, the others must match the
        # out-of-place computation exactly.
        for name, model in self.models.items():
            with self.subTest(model=name):
                amax = input_amax(fold_batchnorm(model), self.x)
                outputs = []
                for inplace in (False, True):
                    quantized, _ = prepare_quantized_model(model, INT8_WEIGHTS, INT8_ACTIVATIONS, amax, inplace=inplace)
                    with torch.no_grad():
                        outputs.append(quantized(self.x))
                torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
                self.assertLess((outputs[0] - model(self.x)).abs().max().item(), 0.5)

    def test_transunet_linear_and_baked_weights_on_grid(self):
        model = self.models["transunet"]
        layers = quantizable_layers(fold_batchnorm(model))
        linear = [n for n, m in layers.items() if isinstance(m, nn.Linear)]
        self.assertEqual(len(linear), 72)  # 12 blocks x (q, k, v, out, fc1, fc2)
        covered = sum(m.weight.numel() for m in layers.values())
        self.assertGreater(covered / sum(p.numel() for p in model.parameters()), 0.99)

        quantized, _ = prepare_quantized_model(model, QuantSpec("int4", "channel"))
        for name in ("stem.root.conv", "stem.body.block1.unit1.conv2", "layers.0.attn.query"):
            weight = quantized.get_submodule(name).weight
            per_channel = weight.reshape(weight.shape[0], -1)
            levels = max(row.unique().numel() for row in per_channel)
            self.assertLessEqual(levels, 15, name)  # INT4: at most 15 levels per output channel

    def test_dynamic_blocks_on_linear_inputs(self):
        # NVFP4-like: weights and activations in blocks of 16 input features.
        spec = QuantSpec("fp4_e2m1", "block", 16, "e4m3")
        quantized, _ = prepare_quantized_model(self.models["transunet"], spec, spec)
        with torch.no_grad():
            out = quantized(self.x)
        self.assertEqual(out.shape, (1, 1, 67, 75))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
