"""Print sample counts, resolutions and mask statistics of prepared datasets.

Reads datasets/<folder>/{imgs,masks} and prints Markdown tables that can be
pasted into docs/datasets/*.md.

Usage:
    python scripts/dataset_stats.py data_Kvasir data_BUSI
    python scripts/dataset_stats.py            # every datasets/data_* and test_* folder with imgs/
    python scripts/dataset_stats.py --csv      # also write <folder>/resolution_counts.csv
"""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def parse_args():
    parser = argparse.ArgumentParser(description="Dataset statistics as Markdown.")
    parser.add_argument("folders", nargs="*", help="Folders inside datasets/ (default: all).")
    parser.add_argument("--top", type=int, default=10, help="Resolutions listed individually.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--csv", action="store_true",
                        help="Also write <folder>/resolution_counts.csv with every resolution and its sample count.")
    return parser.parse_args()


def inspect(pair):
    image_path, mask_path = pair
    with Image.open(image_path) as img:
        size, mode = img.size, img.mode
    with Image.open(mask_path) as mask:
        m = np.asarray(mask.convert("L"))
    return size, mode, image_path.suffix.lower(), mask_path.suffix.lower(), float((m > 127).mean() if m.max() > 1 else (m > 0).mean())


def describe(folder, top, workers, write_csv=False):
    imgs = {p.stem: p for p in (folder / "imgs").iterdir() if p.is_file()}
    masks = {p.stem: p for p in (folder / "masks").iterdir() if p.is_file()}
    pairs = [(imgs[k], masks[k]) for k in sorted(imgs.keys() & masks.keys())]
    with ProcessPoolExecutor(workers) as pool:
        info = list(pool.map(inspect, pairs, chunksize=100))

    sizes = Counter(f"{w} x {h}" for (w, h), *_ in info)
    widths = [w for (w, _), *_ in info]
    heights = [h for (_, h), *_ in info]
    fg = np.array([i[4] for i in info])
    print(f"### {folder.name}\n")
    print(f"- Pairs: {len(pairs)} (unpaired images: {len(imgs.keys() - masks.keys())}, "
          f"unpaired masks: {len(masks.keys() - imgs.keys())})")
    print(f"- Image files: {dict(Counter(i[2] for i in info))}, modes: {dict(Counter(i[1] for i in info))}; "
          f"mask files: {dict(Counter(i[3] for i in info))}")
    print(f"- Distinct resolutions: {len(sizes)}; width {min(widths)}-{max(widths)}, "
          f"height {min(heights)}-{max(heights)} px")
    print(f"- Foreground per mask: mean {fg.mean():.3f}, median {np.median(fg):.3f}, "
          f"min {fg.min():.5f}, max {fg.max():.3f}; empty masks: {(fg == 0).sum()}\n")
    print("| Resolution (W x H) | Samples |\n|---|---:|")
    for size, count in sizes.most_common(top):
        print(f"| {size} | {count} |")
    rest = len(sizes) - top
    if rest > 0:
        print(f"| {rest} other resolutions | {sum(c for _, c in sizes.most_common()[top:])} |")
    print()

    if write_csv:
        counts = Counter((w, h) for (w, h), *_ in info)
        rows = sorted(counts.items(), key=lambda item: (-item[1], -item[0][0], -item[0][1]))
        with (folder / "resolution_counts.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["width", "height", "samples"])
            writer.writerows([w, h, n] for (w, h), n in rows)
        print(f"Wrote {folder / 'resolution_counts.csv'} ({len(rows)} resolutions)\n")


def main():
    args = parse_args()
    folders = ([DATASETS / f for f in args.folders] if args.folders else
               sorted(p for p in DATASETS.iterdir() if (p / "imgs").is_dir()))
    for folder in folders:
        describe(folder, args.top, args.workers, args.csv)


if __name__ == "__main__":
    main()
