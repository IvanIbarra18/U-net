# Kvasir-SEG

Selected with `--dataset Kvasir`. Prepared by `scripts/prepare_kvasir.py`.

## Nature of the dataset

Kvasir-SEG (Jha et al., MMM 2020; the paper is included as
`datasets/data_Kvasir/1911.07069.pdf`, arXiv:1911.07069) contains 1000
colonoscopy frames, each showing at least one **polyp**. The frames come
from the Kvasir dataset, which was collected during endoscopic examinations
in Norway. For every image there is a pixel mask of the polyp area, outlined
by a medical expert and checked by an experienced gastroenterologist. The
task is binary polyp segmentation of RGB endoscopy images, whose
illumination and color depend on the endoscope and its light source.

The download also included bounding boxes (`bbox/`) and images with the boxes
drawn on them (`annotated_images/`). Both serve detection, not segmentation,
so we did not keep them.

## Preparation

- Images are copied byte for byte as `imgs/sample_000000.jpg ... sample_000999.jpg`,
  numbered in sorted order of the original ids.
- The original masks were saved as JPEG, so compression left gray values
  (1, 2, 3, ...) around the polyp border. They are thresholded at 127 and
  stored losslessly as binary 0/255 PNG files (`masks/sample_XXXXXX.png`).
- `mapping.csv` links each sample to its original id. It also stores the
  image size and the fraction of the image covered by the polyp.
- The split is the ordinary seeded random split: Kvasir has no patient
  identifiers and no known duplicate problem. The 5 saved folds are in
  `splits/Kvasir/`.

## Samples and resolution

- **1000 image/mask pairs**: RGB images (3 input channels), no empty masks.
- **Polyp area per image:** mean 15.4%, median 11.4%, min 0.47%, max 81%.
- **333 distinct resolutions:** widths 332–1920 px and heights 352–1072 px.
  88 images have a side shorter than 512 px. The random crop now zero-pads
  them, so the default 512 crop works; `--crop 256` matches Dr. Kim's setup.

| Resolution (W × H) | Samples |
|---|---:|
| 622 × 530 | 78 |
| 626 × 547 | 66 |
| 626 × 546 | 61 |
| 622 × 529 | 56 |
| 622 × 528 | 53 |
| 622 × 531 | 50 |
| 570 × 530 | 33 |
| 570 × 531 | 19 |
| 325 other resolutions | 584 |

## Training notes

Dr. Kim recommended strong geometric and color augmentation for Kvasir, so
that the model generalizes to the lighting of other endoscopy datasets
(`DoubleAffineColorAugment` in `data/transforms.py`, not enabled by default).
Dr. Kim also recommended a 4-level U-Net 32-64-128-256, which is our
`UNetModern --base-channels 32`. See the comment in `data/transforms.py`.

## Reference

D. Jha, P. H. Smedsrud, M. A. Riegler, P. Halvorsen, T. de Lange,
D. Johansen, H. D. Johansen. *Kvasir-SEG: A Segmented Polyp Dataset.*
MultiMedia Modeling (MMM) 2020. arXiv:1911.07069
