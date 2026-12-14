"""Convert the LiTS PNG slices to the project layout, one binary target per dataset.

Source (Kaggle PNG export of the LiTS training set, 131 CT volumes):
    datasets/data_LiTS_CT/dataset_6/dataset_6/
        volume-<patient>_<slice>.png                 CT slice, 256x256, gray stored as RGB
        segmentation-<patient>_livermask_<slice>.png liver mask
        segmentation-<patient>_lesionmask_<slice>.png tumor (lesion) mask

Output (two datasets that share the same patient split):
    datasets/data_LiTS/        liver segmentation,  slices that contain liver
    datasets/data_LiTS_Tumor/  tumor segmentation,  slices that contain tumor
    datasets/test_LiTS/, datasets/test_LiTS_Tumor/   the same, for held-out patients
Each has imgs/ (1-channel PNG), masks/ (binary 0/255 PNG) and mapping.csv
(sample, patient, slice, foreground fraction, split_group = patient).

Decisions (see docs/datasets/LiTS.md):
- File names, not the CSVs, define the slices: the *_mask_empty columns of the
  Kaggle CSVs are inverted, and their train/test split is not ours.
- Only slices whose target mask is non-empty are kept.
- Whole patients are held out for the test set (--test-fraction of the
  patients, chosen with --seed), and data/splits.py keeps every patient on one
  side of the train/validation split through split_group.
- Images are converted to one channel; masks are thresholded and saved 0/255.
Samples are numbered by patient and slice, so the result is reproducible.

Usage:
    python scripts/prepare_lits.py
"""

import argparse
import csv
import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
VOLUME_RE = re.compile(r"^volume-(\d+)_(\d+)\.png$")
TARGETS = {"LiTS": "livermask", "LiTS_Tumor": "lesionmask"}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare LiTS liver and tumor datasets.")
    parser.add_argument("--source", type=Path,
                        default=DATASETS / "data_LiTS_CT" / "dataset_6" / "dataset_6")
    parser.add_argument("--test-fraction", type=float, default=0.15,
                        help="Fraction of patients held out as the test set (default: 0.15).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for choosing test patients.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output folders.")
    return parser.parse_args()


def read_slice(job):
    """Load one slice and both masks; return foreground fractions (no writing)."""
    source, patient, index = job
    stats = {}
    for name, key in TARGETS.items():
        with Image.open(source / f"segmentation-{patient}_{key}_{index}.png") as mask:
            stats[name] = float((np.asarray(mask.convert("L")) > 127).mean())
    return patient, index, stats


def write_sample(job):
    source, patient, index, key, out_imgs, out_masks, sample = job
    with Image.open(source / f"volume-{patient}_{index}.png") as img:
        gray = img.convert("L")
        size = gray.size
        gray.save(out_imgs / f"{sample}.png")
    with Image.open(source / f"segmentation-{patient}_{key}_{index}.png") as mask:
        binary = np.asarray(mask.convert("L")) > 127
    Image.fromarray(binary.astype(np.uint8) * 255).save(out_masks / f"{sample}.png")
    return size


def main():
    args = parse_args()
    slices = sorted(
        (int(m[1]), int(m[2]))
        for m in (VOLUME_RE.match(p.name) for p in args.source.iterdir()) if m
    )
    patients = sorted({p for p, _ in slices})
    print(f"{len(slices)} slices from {len(patients)} patients")

    rng = random.Random(args.seed)
    test_patients = set(rng.sample(patients, round(len(patients) * args.test_fraction)))
    print(f"Held-out test patients ({len(test_patients)}): {sorted(test_patients)}")

    with ProcessPoolExecutor(args.workers) as pool:
        fractions = list(pool.map(read_slice, [(args.source, p, i) for p, i in slices],
                                  chunksize=500))

    for name, key in TARGETS.items():
        for prefix, keep_test in (("data", False), ("test", True)):
            out = DATASETS / f"{prefix}_{name}"
            if out.exists():
                if not args.overwrite:
                    raise SystemExit(f"{out} already exists; use --overwrite to replace it.")
                shutil.rmtree(out)
            (out / "imgs").mkdir(parents=True)
            (out / "masks").mkdir()

            rows = []
            for patient, index, stats in fractions:
                if stats[name] == 0 or (patient in test_patients) != keep_test:
                    continue
                rows.append({
                    "sample": f"sample_{len(rows):06d}",
                    "patient": patient,
                    "slice": index,
                    "foreground_fraction": f"{stats[name]:.4f}",
                    "split_group": f"patient{patient:03d}",
                })

            jobs = [(args.source, r["patient"], r["slice"], key, out / "imgs", out / "masks", r["sample"])
                    for r in rows]
            with ProcessPoolExecutor(args.workers) as pool:
                sizes = list(pool.map(write_sample, jobs, chunksize=200))
            for row, (width, height) in zip(rows, sizes):
                row["width"], row["height"] = width, height

            with (out / "mapping.csv").open("w", newline="", encoding="utf-8") as handle:
                fields = ["sample", "patient", "slice", "width", "height",
                          "foreground_fraction", "split_group"]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

            n_patients = len({r["patient"] for r in rows})
            area = np.array([float(r["foreground_fraction"]) for r in rows])
            print(f"{out.name}: {len(rows)} slices from {n_patients} patients; "
                  f"{key} area per slice mean {area.mean():.3f}, median {np.median(area):.4f}, "
                  f"min {area.min():.5f}")


if __name__ == "__main__":
    main()
