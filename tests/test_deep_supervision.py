"""UNet++ deep supervision: one loss per head (train.py --deep-supervision)."""

import unittest

import torch

from models import build_model
from quantization.bn_fold import fold_batchnorm
from quantization.export_onnx import exportable
from utilis.loss import DeepSupervisionLoss, DiceBCELoss


class TestDeepSupervision(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = build_model("nested", n_channels=3, base_channels=8, deep_supervision=True)
        self.x = torch.rand(2, 3, 37, 45)
        self.mask = (torch.rand(2, 1, 37, 45) > 0.7).float()

    def test_only_nested(self):
        self.assertEqual(len(self.model.heads), 4)
        with self.assertRaises(ValueError):
            build_model("modern", n_channels=3, base_channels=8, deep_supervision=True)

    def test_loss_is_mean_of_head_losses(self):
        criterion = DiceBCELoss()
        heads = self.model(self.x, return_all=True)
        loss, components = DeepSupervisionLoss(criterion)(heads, self.mask, return_components=True)
        per_head = [criterion(h, self.mask, return_components=True) for h in heads]
        torch.testing.assert_close(loss, torch.stack([l for l, _ in per_head]).mean())
        torch.testing.assert_close(components["dice_loss"], torch.stack([c["dice_loss"] for _, c in per_head]).mean())
        # Not the same as a single loss on the averaged output (indirect supervision).
        self.assertFalse(torch.allclose(loss, criterion(torch.stack(heads).mean(0), self.mask)))

    def test_every_head_is_supervised(self):
        heads = self.model(self.x, return_all=True)
        DeepSupervisionLoss(DiceBCELoss())(heads, self.mask).backward()
        for name, head in self.model.heads.items():
            self.assertGreater(head.weight.grad.abs().sum().item(), 0, name)

    def test_inference_output_is_head_average_and_exports(self):
        model = self.model.eval()
        with torch.no_grad():
            heads = model(self.x, return_all=True)
            torch.testing.assert_close(model(self.x), torch.stack(heads).mean(0))
            folded = fold_batchnorm(model)
            torch.testing.assert_close(exportable(folded)(self.x), folded(self.x), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
