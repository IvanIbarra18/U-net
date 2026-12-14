"""Convert the 2018 Data Science Bowl (stage 1 train) to datasets/data_DSB2018/{imgs,masks}.

Source (as downloaded):
    datasets/data_Data_Science_Bowl2018/<image_id>/images/<image_id>.png   RGBA image
    datasets/data_Data_Science_Bowl2018/<image_id>/masks/<nucleus_id>.png  one mask per nucleus

Output:
    datasets/data_DSB2018/imgs/sample_000000.png ...   RGB PNG (alpha channel dropped)
    datasets/data_DSB2018/masks/sample_000000.png ...  binary 0/255, union of all nucleus masks
    datasets/data_DSB2018/mapping.csv                  sample <-> image id, image type, nuclei count

Decisions (see docs/datasets/DSB2018.md):
- Semantic segmentation: the per-nucleus (instance) masks are merged into one
  binary mask. Touching nuclei are no longer separated; the count is kept.
- The alpha channel is constant in every image and is dropped. Three channels
  are kept because the stained brightfield images are real color images.
- Each image is assigned a type (fluorescence = gray with dark background,
  brightfield = color, gray_bright = gray with bright background), written as
  split_stratum so data/splits.py keeps the types' proportions in validation.
Samples are numbered in sorted order of the image ids. The source is not modified.

Usage:
    python scripts/prepare_dsb2018.py
"""

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare DSB2018 in the imgs/masks layout.")
    parser.add_argument("--source", type=Path, default=ROOT / "datasets" / "data_Data_Science_Bowl2018")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "data_DSB2018")
    parser.add_argument("--bright-threshold", type=float, default=100.0,
                        help="Mean intensity (0-255) above which the background counts as bright.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output folder.")
    return parser.parse_args()


def image_type(rgb, bright_threshold):
    gray = (rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all()
    bright = rgb.mean() > bright_threshold
    if gray:
        return "gray_bright" if bright else "fluorescence"
    return "brightfield"


def main():
    args = parse_args()
    folders = sorted(p for p in args.source.iterdir() if (p / "images").is_dir())
    if not folders:
        raise SystemExit(f"No <id>/images folders found in {args.source}")

    if args.output.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.output} already exists; use --overwrite to replace it.")
        shutil.rmtree(args.output)
    out_imgs, out_masks = args.output / "imgs", args.output / "masks"
    out_imgs.mkdir(parents=True)
    out_masks.mkdir()

    rows, overlaps, alpha_varies = [], 0, 0
    for index, folder in enumerate(folders):
        image_files = [p for p in (folder / "images").iterdir() if p.is_file()]
        if len(image_files) != 1:
            raise SystemExit(f"{folder.name}: expected one image, found {len(image_files)}")
        with Image.open(image_files[0]) as img:
            array = np.asarray(img)
            rgb = np.asarray(img.convert("RGB"))
        if array.ndim == 3 and array.shape[-1] == 4:
            alpha_varies += int(not (array[..., 3] == array[..., 3].flat[0]).all())

        mask_files = sorted(p for p in (folder / "masks").iterdir() if p.is_file())
        coverage = np.zeros(rgb.shape[:2], dtype=np.uint16)
        for mask_path in mask_files:
            with Image.open(mask_path) as mask:
                m = np.asarray(mask.convert("L"))
            if m.shape != coverage.shape:
                raise SystemExit(f"{mask_path}: mask {m.shape} vs image {coverage.shape}")
            coverage += m > 127
        overlaps += int((coverage > 1).any())
        nuclei = coverage > 0

        name = f"sample_{index:06d}"
        Image.fromarray(rgb).save(out_imgs / f"{name}.png")
        Image.fromarray(nuclei.astype(np.uint8) * 255).save(out_masks / f"{name}.png")
        kind = image_type(rgb, args.bright_threshold)
        rows.append({
            "sample": name,
            "image_id": folder.name,
            "image_type": kind,
            "num_nuclei": len(mask_files),
            "width": rgb.shape[1],
            "height": rgb.shape[0],
            "foreground_fraction": f"{nuclei.mean():.4f}",
            "split_group": name,
            "split_stratum": kind,
        })

    with (args.output / "mapping.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    nuclei_counts = [r["num_nuclei"] for r in rows]
    area = np.array([float(r["foreground_fraction"]) for r in rows])
    print(f"Wrote {len(rows)} image/mask pairs to {args.output}")
    print(f"Image types: {dict(Counter(r['image_type'] for r in rows))}")
    print(f"Nuclei per image: min {min(nuclei_counts)}, median {int(np.median(nuclei_counts))}, "
          f"max {max(nuclei_counts)}, total {sum(nuclei_counts)}")
    print(f"Nuclei area per image: mean {area.mean():.3f}, median {np.median(area):.3f}, "
          f"min {area.min():.4f}, max {area.max():.3f}; empty masks: {(area == 0).sum()}")
    print(f"Images whose nucleus masks overlap: {overlaps}; images with a non-constant alpha: {alpha_varies}")


if __name__ == "__main__":
    main()
