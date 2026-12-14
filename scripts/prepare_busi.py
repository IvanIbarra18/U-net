"""Convert BUSI to the project layout: datasets/data_BUSI/{imgs,masks}.

Source (as downloaded, renamed to data_BUSI_raw):
    datasets/data_BUSI_raw/{benign,malignant,normal}/
        "benign (1).png"           image
        "benign (1)_mask.png"      lesion mask
        "benign (1)_mask_1.png"    extra mask when the image has several lesions

Output:
    datasets/data_BUSI/imgs/sample_000000.png ...   single-channel (grayscale) PNG
    datasets/data_BUSI/masks/sample_000000.png ...  binary masks (0/255), union of all lesion masks
    datasets/data_BUSI/mapping.csv                  sample <-> original file, class, lesion count,
                                                    duplicate-candidate group

Decisions (see docs/datasets/BUSI.md for the reasoning and references):
- Task: binary lesion segmentation. Multiple lesion masks of one image are merged.
- Normal images (no lesion, empty masks) are left out unless --include-normal.
- The images are grayscale ultrasound stored as 3 identical RGB channels; they are
  converted to one channel (PIL "L"). For R=G=B pixels this is exact.
- Possible duplicates are flagged (exact pixel copies, and near-duplicates by a
  difference hash). They are kept, but mapping.csv gives them a shared
  split_group so data/splits.py never puts copies of one scan on both sides of
  the train/validation split; split_stratum (the class) keeps the proportions.
Samples are numbered by class (benign, malignant[, normal]) and then by the
number in the original file name, so the result is reproducible. The source
folder is not modified.

Usage:
    python scripts/prepare_busi.py
    python scripts/prepare_busi.py --include-normal --output datasets/data_BUSI_with_normal
"""

import argparse
import csv
import hashlib
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NAME_RE = re.compile(r"^(?P<cls>[a-z]+) \((?P<num>\d+)\)(?P<mask>_mask(?:_\d+)?)?$")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare BUSI in the imgs/masks layout.")
    parser.add_argument("--source", type=Path, default=ROOT / "datasets" / "data_BUSI_raw")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "data_BUSI")
    parser.add_argument("--include-normal", action="store_true",
                        help="Also include the normal class (images with empty masks).")
    parser.add_argument("--threshold", type=int, default=127,
                        help="Mask pixels above this value are foreground (default: 127).")
    parser.add_argument("--hash-distance", type=int, default=4,
                        help="Max Hamming distance between 64-bit difference hashes to flag "
                             "two images as near-duplicate candidates (default: 4).")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output folder.")
    return parser.parse_args()


def collect(class_dir):
    """Return {number: {"image": path, "masks": [paths]}} for one class folder."""
    cases = {}
    for path in class_dir.iterdir():
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        match = NAME_RE.match(path.stem)
        if not match:
            raise SystemExit(f"Unexpected file name: {path}")
        case = cases.setdefault(int(match["num"]), {"image": None, "masks": []})
        if match["mask"]:
            case["masks"].append(path)
        else:
            case["image"] = path
    return cases


def difference_hash(gray):
    """64-bit dHash: compare neighbouring pixels of a 9x8 thumbnail."""
    small = np.asarray(Image.fromarray(gray).resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def duplicate_groups(gray_images, max_distance):
    """Union-find over exact pixel copies and near-identical difference hashes."""
    parent = list(range(len(gray_images)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    digests = [hashlib.md5(g.tobytes() + str(g.shape).encode()).hexdigest() for g in gray_images]
    hashes = [difference_hash(g) for g in gray_images]
    exact_pairs = near_pairs = 0
    for i in range(len(gray_images)):
        for j in range(i + 1, len(gray_images)):
            if digests[i] == digests[j]:
                exact_pairs += 1
            elif bin(hashes[i] ^ hashes[j]).count("1") <= max_distance:
                near_pairs += 1
            else:
                continue
            parent[find(i)] = find(j)

    roots = [find(i) for i in range(len(gray_images))]
    sizes = {r: roots.count(r) for r in set(roots)}
    group_ids, labels = {}, []
    for r in roots:
        if sizes[r] == 1:
            labels.append("")
        else:
            labels.append(group_ids.setdefault(r, f"dup{len(group_ids) + 1:03d}"))
    return labels, exact_pairs, near_pairs


def main():
    args = parse_args()
    classes = ["benign", "malignant"] + (["normal"] if args.include_normal else [])
    for cls in classes:
        if not (args.source / cls).is_dir():
            raise SystemExit(f"Missing folder: {args.source / cls}")

    if args.output.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.output} already exists; use --overwrite to replace it.")
        shutil.rmtree(args.output)
    out_imgs, out_masks = args.output / "imgs", args.output / "masks"
    out_imgs.mkdir(parents=True)
    out_masks.mkdir()

    rows, grays, skipped = [], [], []
    for cls in classes:
        cases = collect(args.source / cls)
        for number in sorted(cases):
            case = cases[number]
            if case["image"] is None or not case["masks"]:
                skipped.append(f"{cls} ({number}): image={case['image'] is not None}, "
                               f"masks={len(case['masks'])}")
                continue

            with Image.open(case["image"]) as img:
                rgb = np.asarray(img.convert("RGB"))
                gray = np.asarray(img.convert("L"))
            was_color = not ((rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all())

            lesion = np.zeros(gray.shape, dtype=bool)
            for mask_path in sorted(case["masks"]):
                with Image.open(mask_path) as mask:
                    m = np.asarray(mask.convert("L"))
                if m.shape != gray.shape:
                    raise SystemExit(f"{mask_path.name}: mask {m.shape} vs image {gray.shape}")
                lesion |= m > args.threshold

            name = f"sample_{len(rows):06d}"
            Image.fromarray(gray).save(out_imgs / f"{name}.png")
            Image.fromarray(lesion.astype(np.uint8) * 255).save(out_masks / f"{name}.png")
            grays.append(gray)
            rows.append({
                "sample": name,
                "class": cls,
                "original_file": f"{cls}/{case['image'].name}",
                "num_lesion_masks": len(case["masks"]),
                "width": gray.shape[1],
                "height": gray.shape[0],
                "was_color": int(was_color),
                "foreground_fraction": f"{lesion.mean():.4f}",
            })

    groups, exact_pairs, near_pairs = duplicate_groups(grays, args.hash_distance)
    for row, group in zip(rows, groups):
        row["duplicate_group"] = group
        # Read by data/splits.py: a duplicate group never straddles train and
        # validation, and the split keeps the benign/malignant proportions.
        row["split_group"] = group or row["sample"]
        row["split_stratum"] = row["class"]

    with (args.output / "mapping.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} image/mask pairs to {args.output}")
    for cls in classes:
        print(f"  {cls}: {sum(r['class'] == cls for r in rows)}")
    print(f"Images with several lesion masks (merged): {sum(r['num_lesion_masks'] > 1 for r in rows)}")
    print(f"Images that were not pure grayscale: {sum(r['was_color'] for r in rows)}")
    print(f"Skipped (missing image or mask): {skipped or 'none'}")
    flagged = [g for g in groups if g]
    print(f"Duplicate candidates: {exact_pairs} exact pixel pairs, {near_pairs} near pairs "
          f"(dHash distance <= {args.hash_distance}); {len(flagged)} images in {len(set(flagged))} groups")


if __name__ == "__main__":
    main()
