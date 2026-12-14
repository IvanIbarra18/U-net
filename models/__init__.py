"""Model registry: one place that maps a --model name to its constructor.

train.py, test.py and the quantization scripts build models through
build_model(), so a new architecture only has to be added here. Every model
returns one channel of logits (binary segmentation).
"""

import torch.nn as nn

from models.transunet import TransUNet
from models.unet_attention import UNetAttention
from models.unet_classic import UNetClassic
from models.unet_modern import UNetModern
from models.unet_nested import UNetNested
from models.unet_residual import UNetResidual

MODEL_NAMES = ("modern", "classic", "attention", "nested", "residual", "transunet")

# Models whose width is fixed (--base-channels does not apply).
FIXED_WIDTH_MODELS = ("transunet",)


def build_model(name: str, n_channels: int, base_channels: int = 64, deep_supervision: bool = False) -> nn.Module:
    """Construct the --model `name` with one output channel.

    deep_supervision (UNet++ only): four output heads, averaged at inference.
    """
    if deep_supervision and name != "nested":
        raise ValueError(f"deep_supervision applies only to --model nested, not {name!r}.")
    if name == "modern":
        return UNetModern(n_classes=1, n_channels=n_channels, base_channels=base_channels, batch_norm=True)
    if name == "classic":
        return UNetClassic(1, n_channels=n_channels, base_channels=base_channels)
    if name == "attention":
        return UNetAttention(n_classes=1, n_channels=n_channels, base_channels=base_channels, batch_norm=True)
    if name == "nested":
        return UNetNested(n_classes=1, n_channels=n_channels, base_channels=base_channels, batch_norm=True,
                          deep_supervision=deep_supervision)
    if name == "residual":
        return UNetResidual(n_classes=1, n_channels=n_channels, base_channels=base_channels)
    if name == "transunet":
        return TransUNet(n_classes=1, n_channels=n_channels)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def model_from_checkpoint_args(train_args: dict, override_model=None, override_base_channels=None):
    """(model name, base channels) of a checkpoint, from the args saved by train.py.

    Checkpoints written before --model existed default to the modern U-Net.
    Explicit command-line values win over the stored ones.
    """
    name = override_model or train_args.get("model", "modern")
    base = override_base_channels or train_args.get("base_channels", 64)
    return name, base
