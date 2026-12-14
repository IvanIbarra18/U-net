"""UNet++ (nested U-Net) for binary segmentation.

Reference:
    "UNet++: A Nested U-Net Architecture for Medical Image Segmentation"
    by Zongwei Zhou, Md Mahfuzur Rahman Siddiquee, Nima Tajbakhsh, and
    Jianming Liang. DLMIA 2018 (MICCAI workshop), LNCS 11045, pp. 3-11.
    https://arxiv.org/abs/1807.10165
    Official code: https://github.com/MrGiovanni/UNetPlusPlus
    (keras/helper_functions.py, function UNetPlusPlus: the vanilla model of the
    paper. The keras/segmentation_models "xnet" and the pytorch/nnunet folders
    are later versions with pretrained backbones / nnU-Net blocks.)

What the paper changes in U-Net
-------------------------------
The encoder (backbone) X^{i,0} is the U-Net encoder. The difference is the
skip connections: instead of copying X^{i,0} straight to the decoder, UNet++
fills the gap between encoder and decoder with nested, densely connected
convolution nodes (paper Eq. 1):

    X^{i,j} = H( X^{i-1,j} pooled )                                  j = 0
    X^{i,j} = H( [ U(X^{i+1,j-1}), X^{i,0}, X^{i,1}, ..., X^{i,j-1} ] )   j > 0

    i: level (0 = full resolution), j: position along the skip pathway,
    H: two 3x3 convolutions + ReLU, U: 2x2 transposed convolution, [ ]: concat.

Grid of nodes (4 pooling stages, 15 nodes):

    X00 -> X01 -> X02 -> X03 -> X04 -> output
     |    /      /      /      /
    X10 -> X11 -> X12 -> X13
     |    /      /      /
    X20 -> X21 -> X22
     |    /      /
    X30 -> X31
     |    /
    X40

The ordinary U-Net is the outer path X00-X10-...-X40-X31-X22-X13-X04. The
extra nodes bring the semantic level of the encoder features closer to the
decoder's before they are fused. Node X^{i,j} has 32 * 2^i filters in the
paper (32, 64, 128, 256, 512).

Deep supervision (optional in the paper and in the official code, where it
is off by default): a 1x1 conv head on each of X01, X02, X03, X04. Trained
with one loss per head; at inference either the heads are averaged
("accurate mode") or a single head is used, which allows pruning the network
to UNet++ L1-L4 ("fast mode").

Adaptations to this project
---------------------------
- One output channel of logits (binary segmentation); the sigmoid is applied
  by the loss and the metrics, like in the other models.
- Same-padded convolutions (as in the official code), so the output has the
  size of the input. The transposed convolutions use output_size, so images
  whose sides are not multiples of 16 also work.
- base_channels sets the width: filters are base * (1, 2, 4, 8, 16). Our
  default of 64 matches the other models; the paper uses base_channels=32.
- Blocks. The official code uses Conv-ReLU-Dropout(0.5) twice, no BatchNorm,
  he_normal initialization and an L2 weight penalty of 1e-4 (the paper only
  says "a convolution operation followed by an activation function"). Our
  pipeline builds every model with BatchNorm, so the default here is
  Conv-BN-ReLU twice, like UNetModern, which keeps the comparison between
  architectures about the topology. The official block is available with
  batch_norm=False, dropout=0.5 (the L2 penalty belongs to the optimizer).
  With base_channels=32, n_channels=1 that gives 9,041,601 parameters
  (paper Table 3: 9.04M). The same block in UNetModern gives 7,759,521, the
  exact count the official code states for its U-Net baseline (paper: 7.76M).
- Deep supervision is off by default, as in the official code, and the
  output is the head on X04. With deep_supervision=True the model returns the
  average of the four heads (accurate mode), or all four with
  forward(x, return_all=True). train.py --deep-supervision trains it as in
  the paper, with one BCE + Dice loss per head (utilis/loss.py,
  DeepSupervisionLoss, mean over the heads). Without that flag a model built
  with deep_supervision=True would get a single loss on the average, i.e. only
  indirect supervision of the heads. The paper averages the heads after the
  sigmoid; we average the logits, so the output stays logits like the other
  models (sigmoid(mean) and mean(sigmoid) differ slightly).
- He-normal (Kaiming, fan_in) initialization of the convolutions with zero
  bias, like the official code (Keras truncates the normal; PyTorch does not).
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """H: two 3x3 same-padded convolutions, each with optional BatchNorm, ReLU and optional dropout."""

    def __init__(self, in_channels: int, out_channels: int, batch_norm: bool = True, dropout: float = 0.0) -> None:
        super().__init__()

        layers = []
        for channels_in in (in_channels, out_channels):
            layers.append(nn.Conv2d(channels_in, out_channels, kernel_size=3, padding=1, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))  # element-wise, like Keras Dropout

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetNested(nn.Module):
    """UNet++ (Zhou et al., 2018), 2D, logits output."""

    LEVELS = 5  # X0..X4, i.e. four pooling stages as in the paper

    def __init__(self,n_classes: int = 1,n_channels: int = 3,base_channels: int = 64,batch_norm: bool = True,dropout: float = 0.0,deep_supervision: bool = False,) -> None:
        super().__init__()

        if n_classes < 1 or n_channels < 1 or base_channels < 1:
            raise ValueError("n_classes, n_channels, and base_channels must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.deep_supervision = deep_supervision

        filters = [base_channels * 2**level for level in range(self.LEVELS)]
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # nodes["i_j"] is H of node X^{i,j}; ups["i_j"] is U(X^{i+1,j-1}) feeding it.
        self.nodes = nn.ModuleDict()
        self.ups = nn.ModuleDict()
        for i in range(self.LEVELS):
            for j in range(self.LEVELS - i):
                if j == 0:
                    in_channels = n_channels if i == 0 else filters[i - 1]
                else:
                    self.ups[f"{i}_{j}"] = nn.ConvTranspose2d(filters[i + 1], filters[i], kernel_size=2, stride=2)
                    in_channels = filters[i] * (j + 1)  # upsampled node + X^{i,0..j-1}
                self.nodes[f"{i}_{j}"] = ConvBlock(in_channels, filters[i], batch_norm, dropout)

        # Output heads on X01..X04 (only X04 without deep supervision).
        head_columns = range(1, self.LEVELS) if deep_supervision else [self.LEVELS - 1]
        self.heads = nn.ModuleDict({
            f"0_{j}": nn.Conv2d(filters[0], n_classes, kernel_size=1) for j in head_columns
        })

        self._init_weights()

    def _init_weights(self) -> None:
        """he_normal convolution kernels and zero biases, as in the official code."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_all: bool = False):
        if x.shape[-2] < 16 or x.shape[-1] < 16:
            raise ValueError("Input height and width must be at least 16 pixels for the four pooling stages.")

        # Compute the grid column by column along the anti-diagonals: X^{i,j}
        # needs X^{i+1,j-1} and X^{i,0..j-1}, which this order provides.
        X = {}
        for i in range(self.LEVELS):
            X[i, 0] = self.nodes[f"{i}_0"](x if i == 0 else self.pool(X[i - 1, 0]))
            for k in range(1, i + 1):
                level, j = i - k, k
                skip = X[level, 0]
                up = self.ups[f"{level}_{j}"](X[level + 1, j - 1], output_size=skip.size())
                X[level, j] = self.nodes[f"{level}_{j}"](torch.cat([up] + [X[level, c] for c in range(j)], dim=1))

        outputs = [head(X[0, int(name.split("_")[1])]) for name, head in self.heads.items()]

        if return_all:
            return outputs
        if len(outputs) == 1:
            return outputs[0]
        return torch.stack(outputs).mean(dim=0)
