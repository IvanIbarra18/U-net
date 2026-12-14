"""TransUNet (R50-ViT-B/16) for binary segmentation.

Reference:
    "TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation"
    by Jieneng Chen, Yongyi Lu, Qihang Yu, Xiangde Luo, Ehsan Adeli, Yan Wang,
    Le Lu, Alan L. Yuille, and Yuyin Zhou (2021).
    https://arxiv.org/abs/2102.04306
    Official code: https://github.com/Beckschen/TransUNet
    (networks/vit_seg_modeling.py, vit_seg_modeling_resnet_skip.py, vit_seg_configs.py,
    configuration 'R50-ViT-B_16' with n_skip=3, the one used in the paper)

Architecture
------------
TransUNet is a hybrid CNN-Transformer encoder with a U-Net-style decoder:

1. CNN stem (ResNet-50 v2, first three stages): a 7x7 stride-2 conv
   (H/2, 64 ch), max pooling, then pre-activation bottleneck stages of 3, 4
   and 9 units (H/4 256 ch, H/8 512 ch, H/16 1024 ch). Its convolutions use
   weight standardization and GroupNorm (as in BiT), not BatchNorm. The
   H/2, H/4 and H/8 feature maps are the skip connections.
2. Transformer (ViT-Base): every pixel of the H/16 map becomes a token
   (1x1 "patch" embedding to 768 dims) plus a learned position embedding;
   12 pre-norm layers of 12-head self-attention + MLP (3072). Every token
   attends to every other one, so the bottleneck has a global receptive
   field, which a CNN only reaches through many layers.
3. Cascaded upsampler (CUP): the tokens are reshaped back to an H/16 map,
   a 3x3 conv brings 768 -> 512 channels, then four blocks of
   bilinear x2 upsampling + concat of the skip + two Conv-BN-ReLU
   (256, 128, 64, 16 channels; the last block has no skip). A 3x3 conv
   gives the logits at full resolution.

About 105M parameters, of which ~86M are the Transformer. It does not have
a base-channels knob like our U-Nets: its width is fixed by ViT-B and
ResNet-50, because the point of the design is to reuse their ImageNet
weights.

Pretrained weights
------------------
The paper initializes the ResNet and the Transformer from ImageNet-21k
(file R50+ViT-B_16.npz from Google's ViT release,
https://storage.googleapis.com/vit_models/imagenet21k/R50%2BViT-B_16.npz,
kept in pretrained/ which git ignores); only the decoder starts from scratch.
load_pretrained_npz gives exactly the weights of the official load_from
(checked parameter by parameter); 97.9M of the 105.3M parameters come from
the file. Transformers have no
built-in locality bias and need a lot of data, so trained from scratch on
datasets of a few hundred images they usually do much worse. Use
load_pretrained_npz(path) (train.py --pretrained PATH) for paper-like
results. Without it, the initialization is the official one before loading
(position embeddings at zero, Xavier MLP weights, PyTorch defaults).

Adaptations to this project
---------------------------
- One output channel of logits (binary segmentation) instead of n_classes
  with softmax.
- Any input size (the official code only supports square sizes fixed at
  construction): the position embeddings are stored for the pretrained
  14x14 grid (224x224 input) and bilinearly resized to the actual token
  grid in every forward pass (the official code resizes them once when
  loading weights). Skip maps that come out of the stem one or two pixels
  short are zero-padded at the bottom/right, as the official code does, and
  the decoder upsamples to the exact skip/input sizes. For square inputs
  that are multiples of 16 this is exactly the official computation.
- 1-channel datasets: the image is repeated to 3 channels, as in the
  official forward, so the pretrained stem can be used. Other channel
  counts build the stem with that many input channels (no pretraining).
- Quantization (quantization/): the weight-standardized stem convolutions
  are baked into plain convolutions (bn_fold.py), and the Conv2d and Linear
  layers are quantized. LayerNorm, GroupNorm, softmax and the two
  activation-by-activation products of self-attention (Q K^T and A V) stay
  in floating point.
"""


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- CNN stem (ResNet-50 v2)

class StdConv2d(nn.Conv2d):
    """Convolution with weight standardization (zero mean, unit variance per filter)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)

    @torch.no_grad()
    def to_conv2d(self) -> nn.Conv2d:
        """Equivalent plain Conv2d with the standardized weight (used before quantization)."""
        conv = nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding,
                         self.dilation, self.groups, bias=self.bias is not None,
                         device=self.weight.device, dtype=self.weight.dtype)
        v, m = torch.var_mean(self.weight, dim=[1, 2, 3], keepdim=True, unbiased=False)
        conv.weight.copy_((self.weight - m) / torch.sqrt(v + 1e-5))
        if self.bias is not None:
            conv.bias.copy_(self.bias)
        return conv


class PreActBottleneck(nn.Module):
    """Bottleneck unit 1x1 -> 3x3 (stride) -> 1x1, GroupNorm, projection shortcut when the shape changes."""

    def __init__(self, cin: int, cout: int, cmid: int, stride: int = 1) -> None:
        super().__init__()
        self.gn1 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv1 = StdConv2d(cin, cmid, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv2 = StdConv2d(cmid, cmid, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn3 = nn.GroupNorm(32, cout, eps=1e-6)
        self.conv3 = StdConv2d(cmid, cout, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or cin != cout:
            self.downsample = StdConv2d(cin, cout, kernel_size=1, stride=stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.gn_proj(self.downsample(x)) if hasattr(self, "downsample") else x
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))
        return self.relu(residual + y)


class ResNetV2Stem(nn.Module):
    """Root conv + three bottleneck stages. Returns the H/16 map and the skips [H/8, H/4, H/2]."""

    def __init__(self, in_channels: int = 3, units: tuple = (3, 4, 9), width: int = 64) -> None:
        super().__init__()
        self.root = nn.Sequential()
        self.root.add_module("conv", StdConv2d(in_channels, width, kernel_size=7, stride=2, padding=3, bias=False))
        self.root.add_module("gn", nn.GroupNorm(32, width, eps=1e-6))
        self.root.add_module("relu", nn.ReLU(inplace=True))
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)

        self.body = nn.Sequential()
        cin = width
        for b, (n_units, mult, stride) in enumerate(zip(units, (4, 8, 16), (1, 2, 2)), start=1):
            block = nn.Sequential()
            cout, cmid = width * mult, width * mult // 4
            for u in range(1, n_units + 1):
                block.add_module(f"unit{u}", PreActBottleneck(cin, cout, cmid, stride if u == 1 else 1))
                cin = cout
            self.body.add_module(f"block{b}", block)
        self.out_channels = cin

    def forward(self, x: torch.Tensor):
        x = self.root(x)
        h2, w2 = x.shape[2:]
        targets = [(h2, w2)]
        for _ in range(2):  # nominal H/4 and H/8 sizes
            targets.append(((targets[-1][0] + 1) // 2, (targets[-1][1] + 1) // 2))  # ceil(size / 2)

        features = [x]
        x = self.pool(x)
        for i in range(len(self.body) - 1):
            x = self.body[i](x)
            th, tw = targets[i + 1]
            # Zero-pad at the bottom/right to the nominal size, like the official code.
            features.append(F.pad(x, (0, tw - x.shape[3], 0, th - x.shape[2])))
        x = self.body[-1](x)
        return x, features[::-1]


# ---------------------------------------------------------------- Transformer (ViT-B)

class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, attention_dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden)
        self.attn_dropout = nn.Dropout(attention_dropout)
        self.proj_dropout = nn.Dropout(attention_dropout)  # the official code uses the attention rate here too

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape

        def split(t):
            return t.view(b, n, self.heads, self.head_dim).transpose(1, 2)

        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        # softmax(q k^T / sqrt(d)) v, computed by PyTorch's fused kernels: same result as the
        # official explicit matrices, but without storing the n x n attention matrix, which
        # for full-size validation images (thousands of tokens) would need gigabytes.
        dropout = self.attn_dropout.p if self.training else 0.0
        context = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        return self.proj_dropout(self.out(context.transpose(1, 2).reshape(b, n, -1)))


class Mlp(nn.Module):
    def __init__(self, hidden: int, mlp_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, hidden)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.dropout(F.gelu(self.fc1(x)))))


class TransformerBlock(nn.Module):
    """Pre-norm block: x + MSA(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, hidden: int, heads: int, mlp_dim: int, dropout: float, attention_dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden, eps=1e-6)
        self.attn = Attention(hidden, heads, attention_dropout)
        self.ffn_norm = nn.LayerNorm(hidden, eps=1e-6)
        self.ffn = Mlp(hidden, mlp_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attention_norm(x))
        return x + self.ffn(self.ffn_norm(x))


# ---------------------------------------------------------------- Decoder (CUP)

def conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cout: int, skip_channels: int = 0) -> None:
        super().__init__()
        self.conv1 = conv_bn_relu(cin + skip_channels, cout)
        self.conv2 = conv_bn_relu(cout, cout)

    def forward(self, x: torch.Tensor, size, skip=None) -> torch.Tensor:
        # nn.UpsamplingBilinear2d in the official code = bilinear with align_corners=True.
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


# ---------------------------------------------------------------- Full model

class TransUNet(nn.Module):
    """TransUNet R50-ViT-B/16 (Chen et al., 2021), 2D, logits output."""

    MIN_INPUT_SIZE = 32  # smallest height/width (used by the ONNX export)

    def __init__(self,n_classes: int = 1,n_channels: int = 3,hidden_size: int = 768,num_layers: int = 12,num_heads: int = 12,mlp_dim: int = 3072,dropout: float = 0.1,attention_dropout: float = 0.0,resnet_units: tuple = (3, 4, 9),decoder_channels: tuple = (256, 128, 64, 16),n_skip: int = 3,pos_grid: int = 14,) -> None:
        super().__init__()

        if n_classes < 1 or n_channels < 1:
            raise ValueError("n_classes and n_channels must be positive.")
        if not 0 <= n_skip <= 3:
            raise ValueError("n_skip must be between 0 and 3.")

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.n_skip = n_skip
        self.pos_grid = pos_grid

        # 1-channel images are repeated to 3 channels (official forward).
        stem_in = 3 if n_channels in (1, 3) else n_channels
        self.stem = ResNetV2Stem(stem_in, resnet_units)
        self.patch_embeddings = nn.Conv2d(self.stem.out_channels, hidden_size, kernel_size=1)
        self.position_embeddings = nn.Parameter(torch.zeros(1, pos_grid * pos_grid, hidden_size))
        self.embed_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            TransformerBlock(hidden_size, num_heads, mlp_dim, dropout, attention_dropout) for _ in range(num_layers)
        )
        self.encoder_norm = nn.LayerNorm(hidden_size, eps=1e-6)

        head_channels = 512
        self.conv_more = conv_bn_relu(hidden_size, head_channels)
        skip_channels = [512, 256, 64, 16][:n_skip] + [0] * (4 - n_skip)
        in_channels = [head_channels] + list(decoder_channels[:-1])
        self.decoder = nn.ModuleList(
            DecoderBlock(cin, cout, sk) for cin, cout, sk in zip(in_channels, decoder_channels, skip_channels)
        )
        self.segment = nn.Conv2d(decoder_channels[-1], n_classes, kernel_size=3, padding=1)

    def _position_embeddings(self, h: int, w: int) -> torch.Tensor:
        # Always resized, without a branch on the size (the ONNX export keeps H and W
        # symbolic). Bilinear resizing to the same size returns the input exactly.
        pos = self.position_embeddings
        grid = pos.reshape(1, self.pos_grid, self.pos_grid, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)
        return grid.flatten(2).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] < 32 or x.shape[-1] < 32:
            raise ValueError("Input height and width must be at least 32 pixels.")
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        size = x.shape[2:]

        # Hybrid encoder: CNN stem -> tokens -> Transformer.
        x, features = self.stem(x)
        x = self.patch_embeddings(x)
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2) + self._position_embeddings(h, w)
        tokens = self.embed_dropout(tokens)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.encoder_norm(tokens)

        # Cascaded upsampler.
        x = self.conv_more(tokens.transpose(1, 2).reshape(b, c, h, w))
        sizes = [f.shape[2:] for f in features] + [size]
        for i, block in enumerate(self.decoder):
            skip = features[i] if i < self.n_skip else None
            x = block(x, sizes[i], skip)

        return self.segment(x)

    @torch.no_grad()
    def load_pretrained_npz(self, path) -> None:
        """Load the ImageNet-21k R50+ViT-B_16.npz weights (stem + Transformer), like the official load_from."""
        weights = np.load(path)

        def t(name, conv=False):
            array = weights[name]
            if conv:
                array = array.transpose([3, 2, 0, 1])  # HWIO -> OIHW
            return torch.from_numpy(array)

        def copy(param, value):
            param.copy_(value.reshape(param.shape).to(param))

        if self.stem.root.conv.in_channels != 3:
            raise ValueError("Pretrained weights need a 3-channel (or 1-channel, repeated) stem.")

        copy(self.patch_embeddings.weight, t("embedding/kernel", conv=True))
        copy(self.patch_embeddings.bias, t("embedding/bias"))
        copy(self.encoder_norm.weight, t("Transformer/encoder_norm/scale"))
        copy(self.encoder_norm.bias, t("Transformer/encoder_norm/bias"))

        posemb = t("Transformer/posembed_input/pos_embedding")
        if posemb.shape[1] == self.position_embeddings.shape[1] + 1:
            posemb = posemb[:, 1:]  # drop the class token
        if posemb.shape[1] != self.position_embeddings.shape[1]:
            raise ValueError(f"Position embeddings {tuple(posemb.shape)} do not fit the {self.pos_grid}x{self.pos_grid} grid.")
        copy(self.position_embeddings, posemb)

        for n, layer in enumerate(self.layers):
            root = f"Transformer/encoderblock_{n}"
            for name, linear in (("query", layer.attn.query), ("key", layer.attn.key),
                                 ("value", layer.attn.value), ("out", layer.attn.out)):
                key = f"{root}/MultiHeadDotProductAttention_1/{name}"
                copy(linear.weight, t(f"{key}/kernel").reshape(linear.in_features, linear.out_features).t())
                copy(linear.bias, t(f"{key}/bias"))
            for name, linear in (("Dense_0", layer.ffn.fc1), ("Dense_1", layer.ffn.fc2)):
                copy(linear.weight, t(f"{root}/MlpBlock_3/{name}/kernel").t())
                copy(linear.bias, t(f"{root}/MlpBlock_3/{name}/bias"))
            copy(layer.attention_norm.weight, t(f"{root}/LayerNorm_0/scale"))
            copy(layer.attention_norm.bias, t(f"{root}/LayerNorm_0/bias"))
            copy(layer.ffn_norm.weight, t(f"{root}/LayerNorm_2/scale"))
            copy(layer.ffn_norm.bias, t(f"{root}/LayerNorm_2/bias"))

        copy(self.stem.root.conv.weight, t("conv_root/kernel", conv=True))
        copy(self.stem.root.gn.weight, t("gn_root/scale"))
        copy(self.stem.root.gn.bias, t("gn_root/bias"))
        for bname, block in self.stem.body.named_children():
            for uname, unit in block.named_children():
                p = f"{bname}/{uname}"
                for i in (1, 2, 3):
                    copy(getattr(unit, f"conv{i}").weight, t(f"{p}/conv{i}/kernel", conv=True))
                    copy(getattr(unit, f"gn{i}").weight, t(f"{p}/gn{i}/scale"))
                    copy(getattr(unit, f"gn{i}").bias, t(f"{p}/gn{i}/bias"))
                if hasattr(unit, "downsample"):
                    copy(unit.downsample.weight, t(f"{p}/conv_proj/kernel", conv=True))
                    copy(unit.gn_proj.weight, t(f"{p}/gn_proj/scale"))
                    copy(unit.gn_proj.bias, t(f"{p}/gn_proj/bias"))
