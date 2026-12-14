import math
import random
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class PairTransformDataset(Dataset):

    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # Load one paired image and mask as tensors through BasicDataset.
        sample = self.dataset[index]
        image, mask = sample["image"], sample["mask"]

        # Apply paired augmentations to the image and mask, when configured.
        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return {"image": image, "mask": mask}


def _pair_size(size):
    if isinstance(size, int):
        size = (size, size)
    if not isinstance(size, Sequence) or len(size) != 2:
        raise ValueError("crop_size must be an integer or a pair (height, width)")
    height, width = int(size[0]), int(size[1])
    if height < 1 or width < 1:
        raise ValueError("crop dimensions must be positive")
    return height, width


class DoubleCompose:

    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, image, mask):
        for transform in self.transforms:
            image, mask = transform(image, mask)
        return image, mask

    def __repr__(self):
        names = ", ".join(repr(t) for t in self.transforms)
        return f"{self.__class__.__name__}([{names}])"


class DoubleToFloat:

    def __call__(self, image, mask):
        if not image.is_floating_point():
            max_value = torch.iinfo(image.dtype).max
            image = image.to(torch.float32).div_(max_value)
        return image, mask

    def __repr__(self):
        return f"{self.__class__.__name__}()"


class DoubleRandomCrop:
    """Randomly crop the same spatial region from an image and its mask.
        Samples smaller than the crop are zero-padded to the crop size first.
        Based on the random crop implementation in:
        https://github.com/cosmic-cortex/pytorch-UNet
    """

    def __init__(self, crop_size):
        self.crop_size = _pair_size(crop_size)

    def __call__(self, image, mask):
        if image.ndim != 3 or mask.ndim != 3:
            raise ValueError(
                f"Expected image and mask as (C,H,W) tensors; got "
                f"{tuple(image.shape)} and {tuple(mask.shape)}"
            )
        if image.shape[-2:] != mask.shape[-2:]:
            raise ValueError(
                f"Image/mask spatial sizes differ: "
                f"{tuple(image.shape[-2:])} vs {tuple(mask.shape[-2:])}"
            )

        crop_h, crop_w = self.crop_size
        height, width = image.shape[-2:]
        if crop_h > height or crop_w > width:
            # Smaller than the crop (e.g. some Kvasir/BUSI images): zero-pad
            # evenly on each side. Zero is black in the image and background in
            # the mask; larger samples are unaffected.
            pad_h, pad_w = max(crop_h - height, 0), max(crop_w - width, 0)
            padding = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
            image = F.pad(image, padding, value=0)
            mask = F.pad(mask, padding, value=0)
            height, width = image.shape[-2:]

        top = random.randint(0, height - crop_h)
        left = random.randint(0, width - crop_w)
        return (
            TF.crop(image, top, left, crop_h, crop_w),
            TF.crop(mask, top, left, crop_h, crop_w),
        )

    def __repr__(self):
        return f"{self.__class__.__name__}(crop_size={self.crop_size})"


class DoubleHorizontalFlip:
    """Flip image and mask horizontally with probability p."""

    def __init__(self, p=0.5):
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1]")
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image, mask = TF.hflip(image), TF.hflip(mask)
        return image, mask

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p})"


class DoubleVerticalFlip:
    """Flip image and mask vertically with probability p."""

    def __init__(self, p=0.5):
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1]")
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image, mask = TF.vflip(image), TF.vflip(mask)
        return image, mask

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p})"


class DoubleElasticTransform:
    """Apply the same smooth random deformation to image and binary mask.
        - alpha: controls the magnitude of the displacement in pixels.
        - sigma: controls the smoothness of the displacement field.
        - p: probability of applying the deformation.
        - randinit: when enabled, randomizes alpha between 100 and 300, and sigma between 10 and 15.
    """

    def __init__(self, alpha=250.0, sigma=10.0, p=0.5, randinit=True):
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1]")
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.p = float(p)
        self.randinit = bool(randinit)

    def __call__(self, image, mask):
        if random.random() >= self.p or self.alpha == 0:
            return image, mask
        if image.ndim != 3 or mask.ndim != 3:
            raise ValueError("Expected image and mask tensors with shape (C,H,W) and (1,H,W)")
        if image.shape[-2:] != mask.shape[-2:]:
            raise ValueError("Image and mask must have matching spatial dimensions")

        _, height, width = image.shape
        device = image.device
        dtype = image.dtype
        alpha = random.uniform(100.0, 300.0) if self.randinit else self.alpha
        sigma = random.uniform(10.0, 15.0) if self.randinit else self.sigma

        # Build a low-resolution random field, then upsample it to obtain
        # smooth displacements without requiring SciPy or NumPy conversions.
        min_dim = max(2, int(round(min(height, width) / max(sigma, 1.0))))
        field_h = max(2, min(height, min_dim))
        field_w = max(2, min(width, min_dim))
        displacement = torch.rand(
            1, 2, field_h, field_w, device=device, dtype=torch.float32
        ) * 2.0 - 1.0
        displacement = F.interpolate(
            displacement, size=(height, width), mode="bicubic", align_corners=True
        )
        displacement = displacement * alpha

        # Normalize pixel displacements to grid_sample coordinates [-1, 1].
        y = torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32)
        x = torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        base_grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
        dx = displacement[:, 0] * (2.0 / max(width - 1, 1))
        dy = displacement[:, 1] * (2.0 / max(height - 1, 1))
        grid = base_grid + torch.stack((dx[0], dy[0]), dim=-1).unsqueeze(0)

        image_out = F.grid_sample(
            image.unsqueeze(0), grid, mode="bilinear",
            padding_mode="border", align_corners=True
        ).squeeze(0)
        mask_out = F.grid_sample(
            mask.unsqueeze(0).float(), grid, mode="nearest",
            padding_mode="border", align_corners=True
        ).squeeze(0)
        mask_out = (mask_out > 0.5).to(dtype=mask.dtype)
        return image_out.to(dtype=dtype), mask_out

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(alpha={self.alpha}, sigma={self.sigma}, "
            f"p={self.p}, randinit={self.randinit})"
        )


class GaussianNoise:
    """Add Gaussian noise to an image tensor only."""

    def __init__(self, mean=0.0, std=0.03, p=0.5, clamp=True):
        if std < 0:
            raise ValueError("std must be non-negative")
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1]")
        self.mean = mean
        self.std = std
        self.p = p
        self.clamp = clamp

    def __call__(self, image):
        if random.random() >= self.p:
            return image
        noise = torch.randn_like(image) * self.std + self.mean
        result = image + noise
        return result.clamp(0.0, 1.0) if self.clamp else result

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(mean={self.mean}, std={self.std}, "
            f"p={self.p}, clamp={self.clamp})"
        )

# ---------------------------------------------------------------------------
# Dr. Kim's augmentations
#
# Recommended by Dr. Kim for Kvasir-SEG: train the U-Net with these strong
# geometric and photometric (lighting/colour) augmentations so it becomes
# robust to the illumination and colour differences of other endoscopy
# datasets it may be tested on (other endoscopes, light sources and image
# pipelines). They are available here but NOT enabled in train.py; to use them
# for Kvasir, replace the training transform, for example:
#
#     train_transform = DoubleCompose([
#         DoubleRandomCrop(args.crop_size),
#         DoubleToFloat(),
#         DoubleAffineColorAugment(),          # geometric + colour, as Dr. Kim wrote it
#     ])
#
# Recommended architecture (Dr. Kim, "Hint 1"): a U-Net with 4 levels down,
# widths 32-64-128-256 and a 512-channel bottleneck (16x16 for a 256x256 input),
# 7,763,041 parameters. This is exactly our UNetModern with --base-channels 32
# (same 4 encoder levels, DoubleConv blocks, up-convolutions, concatenated
# skips and 1x1 output conv; the parameter count matches). Our default is
# --base-channels 64 (31.0M parameters). Dr. Kim worked with 256x256 inputs, so:
#
#     python train.py --dataset Kvasir --base-channels 32 --crop 256 ...
#
# What they do, compared with the transforms above:
#   random_affine / DoubleRandomAffine     horizontal and vertical flips (like
#       DoubleHorizontalFlip/DoubleVerticalFlip), plus a random 0/90/180/270 degree
#       turn and one affine warp per image: rotation of -15..+15 degrees, zoom of
#       0.5x..1.5x and a shift of up to 7.5% of the size. Image and mask together.
#   color_jitter / DoubleColorJitter       new: brightness, contrast, saturation,
#       per-channel tint (white balance) and gamma. Image only.
#   affine_color_augment / DoubleAffineColorAugment   both, in that order: the
#       full augmentation as Dr. Kim wrote it.
#
# affine_color_augment() keeps Dr. Kim's original batched implementation: it works on
# a whole batch at once, on CPU or GPU, and gives every image its own random
# change. The Double* classes wrap it for the per-sample (C, H, W) pipeline of
# PairTransformDataset. Adaptations to our pipeline:
#   - any number of channels and any (H, W), not only (B, 3, 256, 256);
#     saturation and tint are colour operations and are skipped for
#     single-channel images (ISBI, BUSI, LiTS);
#   - the 90/270 degree turns are used only for square images, so a
#     rectangular crop keeps its shape;
#   - the geometric and colour parts are also available on their own.
# ---------------------------------------------------------------------------


def random_affine(x, m):
    """Random flips, 90-degree turns and affine warp, applied to images AND masks identically.

    x: images (B, C, H, W), floats in [0, 1]. m: masks (B, 1, H, W), 0.0 or 1.0.
    (if the image turns and the mask does not, the mask no longer marks the lesion)
    """
    B, dev = len(x), x.device
    x, m = x.clone(), m.clone()                          # do not modify the caller's tensors

    f = torch.rand(B, device=dev) < 0.5                  # pick about half the batch ...
    x[f], m[f] = x[f].flip(-1), m[f].flip(-1)            # ... and mirror them left to right
    f = torch.rand(B, device=dev) < 0.5
    x[f], m[f] = x[f].flip(-2), m[f].flip(-2)            # mirror about half of them top to bottom
    square = x.shape[-1] == x.shape[-2]
    k = int(torch.randint(0, 4, (1,))) if square else 2 * int(torch.randint(0, 2, (1,)))
    x, m = torch.rot90(x, k, (2, 3)), torch.rot90(m, k, (2, 3))   # turn by 0, 90, 180 or 270 degrees
                                                                  # (only 0 or 180 if not square)

    # One random affine transform per image: rotation, zoom and shift together.
    ang = (torch.rand(B, device=dev) - 0.5) * (math.pi / 6)                    # rotation: -15 to +15 degrees
    sc = torch.exp(math.log(0.5) + math.log(3.0) * torch.rand(B, device=dev))  # zoom: 0.5x to 1.5x, drawn on a
                                                                               # log scale so shrinking and
                                                                               # enlarging are equally likely
    tx, ty = (torch.rand(2, B, device=dev) - 0.5) * 0.3                        # shift: up to 7.5% of the width
                                                                               # in each direction
    # affine_grid wants, for every OUTPUT pixel, where to read in the INPUT. Dividing by the zoom
    # factor reads from a smaller area (zoom in) when sc > 1 and a larger one (zoom out) when sc < 1.
    th = torch.stack([torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
                      torch.stack([torch.sin(ang) / sc,  torch.cos(ang) / sc, ty], 1)], 1)   # (B, 2, 3)
    g = F.affine_grid(th, list(x.shape), align_corners=False)
    # bilinear for the image (smooth), nearest for the mask (it must stay 0 or 1);
    # anything that comes from outside the picture is filled with 0 (black, and "not lesion")
    x = F.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=False)
    m = (F.grid_sample(m, g, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5).float()
    return x, m


def color_jitter(x):
    """Random brightness, contrast, saturation, tint and gamma: the images ONLY (masks have no colour).

    Each change imitates what another endoscope, light source or image pipeline
    does to the picture. x: images (B, C, H, W), floats in [0, 1].
    """
    B, C, dev = len(x), x.shape[1], x.device
    r = lambda *s: torch.rand(*s, device=dev) * 2 - 1    # random numbers, uniform in [-1, 1]
    x = x * (1 + 0.4 * r(B, 1, 1, 1))                    # brightness: everything 0.6x to 1.4x as bright
    mu = x.mean((1, 2, 3), keepdim=True)
    x = (x - mu) * (1 + 0.4 * r(B, 1, 1, 1)) + mu        # contrast: stretch or squeeze around the image's mean
    if C == 3:
        gray = x.mean(1, keepdim=True)
        x = gray + (x - gray) * (1 + 0.4 * r(B, 1, 1, 1))    # saturation: towards grey (duller) or away (more vivid)
        x = x * (1 + 0.15 * r(B, 3, 1, 1))                   # tint: a different gain for R, G and B (white balance)
    x = x.clamp(0, 1) ** torch.exp(0.4 * r(B, 1, 1, 1))  # gamma: brighten or darken the mid-tones
    return x.clamp(0, 1)                                 # back into [0, 1], as the loop expects


def affine_color_augment(x, m):
    """Random affine (image + mask), then colour jitter (image), on a batch (Dr. Kim's full augmentation).

    x: images (B, C, H, W), floats in [0, 1]. m: masks (B, 1, H, W), 0.0 or 1.0.
    Each image gets its own random change, and a new one every epoch, so the
    network never sees exactly the same picture twice. Works on CPU or GPU.
    """
    x, m = random_affine(x, m)
    return color_jitter(x), m


def _on_one_sample(fn, image, mask):
    """Run a batched (B, C, H, W) augmentation on one (C, H, W) sample."""
    if not image.is_floating_point():
        raise TypeError("These augmentations expect a float image in [0, 1]; "
                        "place them after DoubleToFloat().")
    x, m = fn(image.unsqueeze(0), mask.unsqueeze(0).float())
    return x.squeeze(0).to(image.dtype), m.squeeze(0).to(mask.dtype)


class DoubleAffineColorAugment:
    """Random affine + colour jitter for one image/mask pair (see affine_color_augment)."""

    def __call__(self, image, mask):
        return _on_one_sample(affine_color_augment, image, mask)

    def __repr__(self):
        return f"{self.__class__.__name__}()"


class DoubleRandomAffine:
    """Flips, 90-degree turns and a random rotation/zoom/shift for one image/mask pair (see random_affine)."""

    def __call__(self, image, mask):
        return _on_one_sample(random_affine, image, mask)

    def __repr__(self):
        return f"{self.__class__.__name__}()"


class DoubleColorJitter:
    """Random brightness, contrast, saturation, tint and gamma; the mask is returned unchanged.

    Takes (image, mask) like the other Double* transforms so it fits in DoubleCompose.
    """

    def __call__(self, image, mask):
        if not image.is_floating_point():
            raise TypeError("DoubleColorJitter expects a float image in [0, 1]; place it after DoubleToFloat().")
        return color_jitter(image.unsqueeze(0)).squeeze(0).to(image.dtype), mask

    def __repr__(self):
        return f"{self.__class__.__name__}()"
