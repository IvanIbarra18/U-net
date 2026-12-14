"""Attention U-Net for binary segmentation (2D).

Reference:
    "Attention U-Net: Learning Where to Look for the Pancreas"
    by Ozan Oktay, Jo Schlemper, Loic Le Folgoc, Matthew Lee, Mattias Heinrich,
    Kazunari Misawa, Kensaku Mori, Steven McDonagh, Nils Y. Hammerla,
    Bernhard Kainz, Ben Glocker, and Daniel Rueckert (MIDL 2018)
    https://arxiv.org/abs/1804.03999
    Official code: https://github.com/ozan-oktay/attention-gated-networks
    (models/networks/unet_CT_single_att_dsv_3D.py, models/layers/grid_attention_layer.py)

What the paper adds to U-Net
----------------------------
The encoder, the bottleneck and the decoder blocks are ordinary U-Net double
convolutions (3x3 conv, BN, ReLU, twice). The attention mechanism lives only
in the skip connections: before an encoder feature map x is concatenated in
the decoder, an attention gate (AG) multiplies every pixel of x by a
coefficient alpha in [0, 1]. alpha is computed from x and from a gating
signal g, which is the coarser decoder feature map one level below
(additive attention, paper Eq. 1-2):

    q     = psi( ReLU( theta(x) + phi(g) ) )      theta: 2x2 conv, stride 2
    alpha = upsample( sigmoid(q) )                 phi, psi: 1x1 convs
    x_hat = W(alpha * x)                           W: 1x1 conv + BN

so the network learns to suppress background regions and keep the features
of the target structure. The other differences from our UNetClassic and
UNetModern, all taken from the official implementation:

- Gates on the three coarsest skip connections only. The finest skip
  (full resolution) is concatenated without a gate, as in the official code.
- The gating signal of the deepest gate is the bottleneck passed through a
  1x1 conv + BN + ReLU; the other gates are gated by the decoder output of the
  level below.
- Decoder upsampling is bilinear interpolation (no transposed convolution).
- Deep supervision: each decoder level is mapped to the output classes by a
  1x1 conv and upsampled to the input size, and a final 1x1 conv combines the
  four maps into the output. The loss is applied to that single output, as in
  the official code, so the model fits our training loop unchanged.
- Kaiming-normal (fan_in) initialization of the convolutions, BN weights
  drawn from N(1, 0.02). (The paper says the gates are initialized to let
  all features pass; the official code uses this Kaiming initialization,
  which we follow.)

Adaptations to this project
---------------------------
- 2D instead of 3D (the paper segments CT volumes): Conv3d -> Conv2d,
  trilinear -> bilinear, 2x2x2 -> 2x2 pooling and gate subsampling.
- One output channel of logits (binary segmentation), like the other models.
- Same-padded convolutions, so the output has the size of the input.
  Upsampling uses the exact size of the skip connection, so validation and
  test images of any size work (the official code assumes even sizes).
- base_channels sets the width: filters are base * (1, 2, 4, 8, 16). Our
  default of 64 matches UNetClassic/UNetModern; the official configuration
  uses feature_scale=4, i.e. base_channels=16.
- F.interpolate uses align_corners=False (the current PyTorch default); the
  official code was written for PyTorch 0.3, whose F.upsample aligned corners.
- forward(x, return_attention=True) also returns the attention maps of the
  three gates (coarsest first), useful to visualize where the model looks.

The official repository also has a two-gates-per-skip variant
(unet_CT_multi_att_dsv_3D); this file implements the single-gate model
described in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two 3x3 same-padded convolutions, each followed by optional BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, batch_norm: bool = True) -> None:
        super().__init__()

        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    """Additive attention gate (official GridAttentionBlock, mode 'concatenation').

    x: skip-connection features (in_channels, H, W).
    g: gating signal from the coarser level (gating_channels, about H/2 x W/2).
    Returns the gated features W(alpha * x) and the attention map alpha (1, H, W).
    """

    def __init__(self, in_channels: int, gating_channels: int, inter_channels: int) -> None:
        super().__init__()

        # theta subsamples x by 2 so that it matches the resolution of g.
        self.theta = nn.Conv2d(in_channels, inter_channels, kernel_size=2, stride=2, bias=False)
        self.phi = nn.Conv2d(gating_channels, inter_channels, kernel_size=1)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1)

        # Output transform of the gated features.
        self.W = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
        )

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        theta_x = self.theta(x)
        phi_g = F.interpolate(self.phi(g), size=theta_x.shape[2:], mode="bilinear", align_corners=False)
        f = F.relu(theta_x + phi_g, inplace=True)

        alpha = torch.sigmoid(self.psi(f))
        alpha = F.interpolate(alpha, size=x.shape[2:], mode="bilinear", align_corners=False)

        return self.W(alpha * x), alpha


class GatedSkip(nn.Module):
    """Attention gate followed by a 1x1 conv + BN + ReLU (official MultiAttentionBlock, one gate)."""

    def __init__(self, in_channels: int, gating_channels: int) -> None:
        super().__init__()
        self.gate = AttentionGate(in_channels, gating_channels, inter_channels=in_channels)
        self.combine = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gated, alpha = self.gate(x, g)
        return self.combine(gated), alpha


class UpBlock(nn.Module):
    """Bilinear upsampling to the skip size, concatenation, double convolution."""

    def __init__(self, in_channels: int, skip_channels: int, batch_norm: bool = True) -> None:
        super().__init__()
        self.conv = DoubleConv(in_channels + skip_channels, skip_channels, batch_norm)

    def forward(self, skip: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNetAttention(nn.Module):
    """Attention U-Net (Oktay et al., 2018) with deep supervision, 2D, logits output."""

    def __init__(self, n_classes: int = 1, n_channels: int = 3, base_channels: int = 64, batch_norm: bool = True) -> None:
        super().__init__()

        if n_classes < 1 or n_channels < 1 or base_channels < 1:
            raise ValueError("n_classes, n_channels, and base_channels must be positive.")

        self.n_channels = n_channels
        self.n_classes = n_classes

        filters = [base_channels * 2**level for level in range(5)]

        # Encoder
        self.enc1 = DoubleConv(n_channels, filters[0], batch_norm)
        self.enc2 = DoubleConv(filters[0], filters[1], batch_norm)
        self.enc3 = DoubleConv(filters[1], filters[2], batch_norm)
        self.enc4 = DoubleConv(filters[2], filters[3], batch_norm)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck and the gating signal of the deepest attention gate.
        self.bottleneck = DoubleConv(filters[3], filters[4], batch_norm)
        gating = [nn.Conv2d(filters[4], filters[4], kernel_size=1)]
        if batch_norm:
            gating.append(nn.BatchNorm2d(filters[4]))
        gating.append(nn.ReLU(inplace=True))
        self.gating = nn.Sequential(*gating)

        # Attention gates on the skip connections of levels 4, 3 and 2.
        self.att4 = GatedSkip(filters[3], gating_channels=filters[4])
        self.att3 = GatedSkip(filters[2], gating_channels=filters[3])
        self.att2 = GatedSkip(filters[1], gating_channels=filters[2])

        # Decoder
        self.up4 = UpBlock(filters[4], filters[3], batch_norm)
        self.up3 = UpBlock(filters[3], filters[2], batch_norm)
        self.up2 = UpBlock(filters[2], filters[1], batch_norm)
        self.up1 = UpBlock(filters[1], filters[0], batch_norm)

        # Deep supervision: one map per decoder level, combined by a 1x1 conv.
        self.dsv4 = nn.Conv2d(filters[3], n_classes, kernel_size=1)
        self.dsv3 = nn.Conv2d(filters[2], n_classes, kernel_size=1)
        self.dsv2 = nn.Conv2d(filters[1], n_classes, kernel_size=1)
        self.dsv1 = nn.Conv2d(filters[0], n_classes, kernel_size=1)
        self.segment = nn.Conv2d(n_classes * 4, n_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialization of the official code (weights_init_kaiming)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        if x.shape[-2] < 16 or x.shape[-1] < 16:
            raise ValueError("Input height and width must be at least 16 pixels for the four pooling stages.")

        size = x.shape[2:]

        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        # Decoder: each skip connection is gated by the level below.
        s4, a4 = self.att4(e4, self.gating(b))
        d4 = self.up4(s4, b)
        s3, a3 = self.att3(e3, d4)
        d3 = self.up3(s3, d4)
        s2, a2 = self.att2(e2, d3)
        d2 = self.up2(s2, d3)
        d1 = self.up1(e1, d2)

        # Deep supervision (as in the official code): fused, not auxiliary losses.
        # - dsv1..dsv4 (1x1 convs) map each decoder level d1 (H), d2 (H/2),
        #   d3 (H/4), d4 (H/8) to n_classes logit maps.
        # - The maps of d2..d4 are bilinearly upsampled to the input size and
        #   the four maps are concatenated (4 * n_classes channels).
        # - self.segment (1x1 conv) fuses them into the final logits: per pixel,
        #   a learned weighted sum of the four maps plus a bias.
        # - The model returns only these fused logits, so the loss supervises
        #   the fused prediction alone; the intermediate maps get gradient only
        #   through it and are never compared with the mask on their own.
        def to_input_size(t: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t, size=size, mode="bilinear", align_corners=False)

        logits = self.segment(torch.cat([
            self.dsv1(d1),
            to_input_size(self.dsv2(d2)),
            to_input_size(self.dsv3(d3)),
            to_input_size(self.dsv4(d4)),
        ], dim=1))

        if return_attention:
            return logits, (a4, a3, a2)
        return logits
