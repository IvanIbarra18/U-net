# ISIC (ISIC 2016, lesion segmentation)

Selected with `--dataset ISIC`. The held-out test set is `datasets/test_ISIC`
(`test.py --split full`).

## Nature of the dataset

These are **dermoscopic images of skin lesions** from the International Skin
Imaging Collaboration (ISIC) archive. Each image comes with a binary mask of
the lesion, drawn by experts. Our training and test folders contain 900 and
379 images. These are exactly the sizes of the ISIC 2016 challenge, Part 1
"Lesion Segmentation" (Gutman et al., 2016), which was held at ISBI 2016.
The images include benign lesions and melanomas, taken with different
dermoscopes and cameras, which explains the wide range of resolutions. The
task is binary lesion segmentation of RGB images.

## Format

- `imgs/sample_XXXXXX.jpg` (RGB, 3 input channels) and
  `masks/sample_XXXXXX.png` (binary).
- The split is the ordinary seeded random split of the 900 training images,
  with 90 used for validation. The 5 saved folds are in `splits/ISIC/`.

## Samples and resolution

| Folder | Pairs | Distinct resolutions | Width (px) | Height (px) | Lesion area (mean / median) |
|---|---:|---:|---|---|---|
| `data_ISIC` | 900 | 74 | 576–4288 | 542–2848 | 27.1% / 21.3% |
| `test_ISIC` | 379 | 43 | 576–4288 | 540–2848 | 28.2% / 23.5% |

No mask is empty. The most common resolutions are:

| Resolution (W × H) | `data_ISIC` | `test_ISIC` |
|---|---:|---:|
| 1024 × 768 | 450 | 210 |
| 3024 × 2016 | 70 | 15 |
| 767 × 576 | 51 | 17 |
| 4288 × 2848 | 51 | 25 |
| 2048 × 1536 | 43 | 16 |
| 3072 × 2304 | 41 | 15 |
| 919 × 802 | 39 | 15 |
| 1504 × 1129 | 37 | 13 |
| other resolutions | 118 (66 sizes) | 53 (35 sizes) |

Validation and test run on the full image. The largest images (4288 × 2848,
12 megapixels) are why ISIC validation needs so much GPU memory: about 42 GB
at base 64 in the base-channels sweep on the L40S.

## Reference

D. Gutman, N. C. F. Codella, E. Celebi, B. Helba, M. Marchetti, N. Mishra,
A. Halpern. *Skin Lesion Analysis toward Melanoma Detection: A Challenge at
the International Symposium on Biomedical Imaging (ISBI) 2016, hosted by the
International Skin Imaging Collaboration (ISIC).* arXiv:1605.01397
