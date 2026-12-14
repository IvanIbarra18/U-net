"""Residual U-Net (ResUNet) for binary segmentation.

Reference:
    "Road Extraction by Deep Residual U-Net"
    by Zhengxin Zhang, Qingjie Liu, and Yunhong Wang.
    IEEE Geoscience and Remote Sensing Letters 15(5), 749-753 (2018).
    doi:10.1109/LGRS.2018.2802944, https://arxiv.org/abs/1711.10684
    The authors did not release code; this file follows the paper's text,
    Fig. 3 and Table 1.

What the paper changes in U-Net
-------------------------------
Every double convolution of U-Net is replaced by a residual unit with full
pre-activation (He et al., 2016, "Identity Mappings in Deep Residual
Networks"):

    y = shortcut(x) + Conv3x3( ReLU( BN( Conv3x3( ReLU( BN(x) ) ) ) ) )

The shortcut makes each unit learn a correction to its input, which eases
the propagation of information and gradients. The other differences:

- Downsampling with a stride of 2 in the first convolution of a unit, instead
  of max pooling. The bridge (bottleneck) also downsamples.
- The first unit receives the raw image, so its first BN-ReLU is left out:
  Conv -> BN -> ReLU -> Conv.
- Decoder: upsampling of the lower level, concatenation with the encoder
  features of the same level, residual unit.
- Output: 1x1 convolution (+ sigmoid, applied here by the loss/metrics).

Paper configuration (Table 1, 224x224 input): encoder levels 64, 128, 256,
bridge 512, decoder 256, 128, 64, i.e. three downsampling steps in total,
"7.8M" parameters. That is depth=3 here.

Adaptations to this project
---------------------------
- depth = number of downsampling steps. The default depth=4 (encoder
  base * (1, 2, 4, 8), bridge base * 16) matches UNetModern, UNetAttention and
  UNetNested, so with the same --base-channels the comparison isolates the
  effect of the residual units. depth=3 with base_channels=64 is the paper's
  network: 8,220,993 parameters for 3 input channels, of which 433,088 are
  the 1x1 projection shortcuts (see below). Without them, 7,787,905, which
  is the paper's "7.8M", so the paper's count apparently leaves the
  projections out.
- One output channel of logits (binary segmentation).
- Shortcut when the shape changes: the paper only writes h(x) = x (identity),
  which is impossible when the number of channels or the resolution changes.
  We use the usual projection, a 1x1 convolution (with the unit's stride)
  followed by BN; where the shape does not change the shortcut is the
  identity.
- Upsampling: the paper does not name the method. We use nearest-neighbor
  interpolation (the default of Keras UpSampling2D used by common
  reimplementations; no parameters) to the exact size of the skip
  connection, so inputs of any size work.
- Loss: the paper trains with MSE; our pipeline uses BCE + Dice for every
  model.
- Convolutions that feed a BN directly have no bias; PyTorch's default
  initialization (the paper does not specify one).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualUnit(nn.Module):
    """Full pre-activation residual unit: BN-ReLU-Conv-BN-ReLU-Conv + shortcut.

    stride=2 halves the resolution in the first convolution and in the
    shortcut. first=True drops the leading BN-ReLU (unit applied to the image).
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, first: bool = False) -> None:
        super().__init__()

        layers = []
        if not first:
            layers += [nn.BatchNorm2d(in_channels), nn.ReLU(inplace=False)]
        layers += [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        ]
        self.residual = nn.Sequential(*layers)

        if in_channels == out_channels and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shortcut(x) + self.residual(x)


class UNetResidual(nn.Module):
    """Deep Residual U-Net (Zhang et al., 2018), 2D, logits output."""

    # The pre-activation BN of each unit follows a residual addition and is
    # followed by a ReLU, so it cannot be folded into a convolution
    # (quantization/bn_fold.py keeps it as a scale and shift).
    ALLOW_UNFOLDED_BN = True

    def __init__(self, n_classes: int = 1, n_channels: int = 3, base_channels: int = 64, depth: int = 4) -> None:
        super().__init__()

        if n_classes < 1 or n_channels < 1 or base_channels < 1:
            raise ValueError("n_classes, n_channels, and base_channels must be positive.")
        if depth < 1:
            raise ValueError("depth must be at least 1.")

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.depth = depth

        filters = [base_channels * 2**level for level in range(depth + 1)]  # last one is the bridge

        # Encoder: level 1 at full resolution, each further level halves it.
        self.encoder = nn.ModuleList([ResidualUnit(n_channels, filters[0], stride=1, first=True)])
        for level in range(1, depth):
            self.encoder.append(ResidualUnit(filters[level - 1], filters[level], stride=2))

        # Bridge: one more downsampling step.
        self.bridge = ResidualUnit(filters[depth - 1], filters[depth], stride=2)

        # Decoder: upsample, concatenate the skip of the same level, residual unit.
        self.decoder = nn.ModuleList(
            ResidualUnit(filters[level + 1] + filters[level], filters[level], stride=1)
            for level in reversed(range(depth))
        )

        self.segment = nn.Conv2d(filters[0], n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        min_size = 2**self.depth
        if x.shape[-2] < min_size or x.shape[-1] < min_size:
            raise ValueError(f"Input height and width must be at least {min_size} pixels for depth={self.depth}.")

        skips = []
        for unit in self.encoder:
            x = unit(x)
            skips.append(x)

        x = self.bridge(x)

        for unit, skip in zip(self.decoder, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
            x = unit(torch.cat([x, skip], dim=1))

        return self.segment(x)
