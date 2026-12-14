"""Convert Kvasir-SEG to the project layout: datasets/data_Kvasir/{imgs,masks}.

Source (as downloaded):
    datasets/data_Kvasir_SEG/images/<id>.jpg   RGB colonoscopy frames
    datasets/data_Kvasir_SEG/masks/<id>.jpg    polyp masks (JPEG, grayscale)
    datasets/data_Kvasir_SEG/bbox/, annotated_images/   not needed for segmentation

Output:
    datasets/data_Kvasir/imgs/sample_000000.jpg ...   images copied byte for byte
    datasets/data_Kvasir/masks/sample_000000.png ...  binary masks (0/255) as PNG
    datasets/data_Kvasir/mapping.csv                  sample name <-> original id
    datasets/data_Kvasir/<paper>.pdf                  copied if present

The masks were saved as JPEG, so compression left gray values around the polyp
border (0, 1, 2, ... 255). They are thresholded at 127 and stored as lossless
PNG, so the mask on disk is exactly the binary mask used in training.
Samples are numbered in sorted order of the original ids, so the result is
reproducible. The source folder is not modified.

Usage:
    python scripts/prepare_kvasir.py
    python scripts/prepare_kvasir.py --source datasets/data_Kvasir_SEG --output datasets/data_Kvasir
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Kvasir-SEG in the imgs/masks layout.")
    parser.add_argument("--source", type=Path, default=ROOT / "datasets" / "data_Kvasir_SEG")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "data_Kvasir")
    parser.add_argument("--threshold", type=int, default=127,
                        help="Mask pixels above this value are foreground (default: 127).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing output folder.")
    return parser.parse_args()


def main():
    args = parse_args()
    images_dir, masks_dir = args.source / "images", args.source / "masks"
    for directory in (images_dir, masks_dir):
        if not directory.is_dir():
            raise SystemExit(f"Missing folder: {directory}")

    images = {p.stem: p for p in images_dir.iterdir() if p.is_file()}
    masks = {p.stem: p for p in masks_dir.iterdir() if p.is_file()}
    if images.keys() != masks.keys():
        only_img = sorted(images.keys() - masks.keys())
        only_mask = sorted(masks.keys() - images.keys())
        raise SystemExit(f"Unpaired files. Images only: {only_img[:5]}, masks only: {only_mask[:5]}")

    if args.output.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.output} already exists; use --overwrite to replace it.")
        shutil.rmtree(args.output)
    out_imgs, out_masks = args.output / "imgs", args.output / "masks"
    out_imgs.mkdir(parents=True)
    out_masks.mkdir()

    rows = []
    for index, original_id in enumerate(sorted(images)):
        name = f"sample_{index:06d}"
        image_path, mask_path = images[original_id], masks[original_id]

        with Image.open(image_path) as img, Image.open(mask_path) as mask:
            if img.size != mask.size:
                raise SystemExit(f"{original_id}: image {img.size} vs mask {mask.size}")
            width, height = img.size
            binary = np.asarray(mask.convert("L")) > args.threshold

        shutil.copy2(image_path, out_imgs / f"{name}{image_path.suffix.lower()}")
        Image.fromarray(binary.astype(np.uint8) * 255).save(out_masks / f"{name}.png")
        rows.append({
            "sample": name,
            "original_id": original_id,
            "width": width,
            "height": height,
            "foreground_fraction": f"{binary.mean():.4f}",
        })

    with (args.output / "mapping.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for pdf in args.source.glob("*.pdf"):
        shutil.copy2(pdf, args.output / pdf.name)

    fractions = np.array([float(r["foreground_fraction"]) for r in rows])
    sizes = {(r["width"], r["height"]) for r in rows}
    print(f"Wrote {len(rows)} image/mask pairs to {args.output}")
    print(f"Distinct image sizes: {len(sizes)}")
    print(f"Polyp area per image: mean {fractions.mean():.3f}, "
          f"min {fractions.min():.4f}, max {fractions.max():.3f}; "
          f"empty masks: {(fractions == 0).sum()}")


if __name__ == "__main__":
    main()
