# LiTS: preparation notes

This document records what we found in the LiTS data and how it was
converted for this project. The conversion is done by `scripts/prepare_lits.py`.
It produces two datasets:

- `--dataset LiTS`: liver segmentation.
- `--dataset LiTS_Tumor`: tumor segmentation.

## 1. The dataset

The Liver Tumor Segmentation Benchmark (LiTS) comes from the LiTS challenge
held at ISBI and MICCAI 2017 (Bilic et al., *Medical Image Analysis*, 2023).
It consists of contrast-enhanced abdominal CT scans collected at several
clinical sites. Experts labeled every voxel as background, liver, or liver
tumor. The public training set has 131 CT volumes with labels. The 70 test
volumes are released without labels.

Our copy is not the original NIfTI release. It is a PNG export from Kaggle,
which the CSV paths call `lits-png`. Every volume was cut into 2D axial
slices, and each slice is stored as three PNG files of **256 × 256 pixels**:

```
volume-<patient>_<slice>.png                   CT slice (8-bit, gray stored as RGB)
segmentation-<patient>_livermask_<slice>.png   liver mask
segmentation-<patient>_lesionmask_<slice>.png  tumor mask
```

The export contains 58,638 slices from 131 patients (`patient` 0–130), with
74 to 987 slices per patient. Raw files are in
`datasets/data_LiTS_CT/dataset_6/dataset_6/`.

## 2. What we noticed

1. **The masks looked completely black.** The masks were stored with values
   0 and 1, not 0 and 255. An image viewer shows 1 as almost pure black. On
   top of that, most slices really are empty, because they do not reach the
   liver. We rescaled the raw mask files in place to 0/255, so they can be
   inspected visually: 26,257 non-empty masks were changed, and empty masks
   stay all zero. Labels are not affected, because the data loader binarizes
   masks of either scale.
2. **The `*_mask_empty` columns of the Kaggle CSVs are inverted.** In a random
   sample of 400 slices, the flags did not match the actual masks in any
   case. We ignore the CSVs completely and derive everything from the files.
   After correction, 19,143 slices contain liver (33%) and 7,114 contain tumor
   (12%).
3. **The CSVs carry someone else's split.** `lits_train.csv`, `lits_test.csv`
   and `lits_probe.csv` divide the patients 80/11/11, and `probe` is
   identical to `test`. We do not use these files.
4. **The tumor always lies inside the liver.** In the slices we checked, the
   tumor mask was entirely within the liver mask.
5. **The intensities are already windowed.** The CT values (Hounsfield units)
   were mapped to 8 bits by the exporter, with an unknown window. We cannot
   re-window the data.
6. **The orientation is flipped** relative to the radiological convention:
   the spine appears at the top of the image. Image and mask are aligned, so
   this does not affect training, but it matters if these images are compared
   with other CT data.
7. **The slices are downsampled.** LiTS volumes are normally 512 × 512 in
   plane; this export is 256 × 256.

## 3. Decisions

### 3.1 Two binary targets, two datasets

Our pipeline segments one class at a time, so the two targets became two
datasets that use the same patient split:

| Dataset | Target | Slices kept | Character |
|---|---|---|---|
| `LiTS` | liver | slices with any liver | large organ, about 7% of the slice; expected Dice around 0.95 |
| `LiTS_Tumor` | tumor | slices with any tumor | small objects, median 0.3% of the slice; much harder |

Liver is the clean starting point. Tumor is the more interesting case for
quantization, because small structures should be the first to suffer from
reduced precision.

### 3.2 Only slices that contain the target

About two thirds of the slices have no liver, and 88% have no tumor. If we
kept them, empty masks would dominate the mean Dice. Our Dice uses +1
smoothing: an empty prediction on an empty mask scores 1.0, and a few
false-positive pixels score close to 0. This is the same reasoning as for
the normal images in BUSI. Each dataset therefore keeps only the slices
where its target mask is non-empty.

Some kept slices contain very little foreground. Masks with fewer than 50
pixels make up 1.4% of the liver slices but 24% of the tumor slices. We keep
them, but they make the tumor Dice noisy.

### 3.3 Patient-level split and a held-out test set

Neighboring slices of one CT volume are nearly identical. A slice-level
random split would put almost the same image in training and in validation.
We therefore split by patient everywhere:

- **Test set:** 20 of the 131 patients (15%, chosen with seed 42) are held
  out in `datasets/test_LiTS` and `datasets/test_LiTS_Tumor`. Evaluate them
  with `test.py --split full` only once, for the final results. LiTS has no
  public labeled test set, so this is our replacement. Held-out patients:
  6, 7, 8, 22, 23, 26, 28, 35, 50, 55, 56, 57, 59, 62, 70, 71, 107, 108,
  114, 129.
- **Train/validation:** `mapping.csv` gives every slice
  `split_group = patient`. `data/splits.py` keeps each patient entirely on
  one side, both for the default random split (`--seed`) and for the saved
  folds in `splits/LiTS*/`. Validation is about 10% of the slices: 11
  patients for liver and 16 patients for tumor.

### 3.4 Format

- **Images** are converted to one channel (PIL `L`). The three RGB channels
  were identical, so the conversion is exact. The model is built with one
  input channel (`data/registry.py`).
- **Masks** are thresholded and stored as binary 0/255 PNG files.
- **Crop size:** the slices are only 256 × 256, so train with `--crop 256` or
  smaller. With the default 512 crop, the padding in `DoubleRandomCrop`
  would add three times as many zero pixels as there are real ones.

## 4. Samples and resolution

| Folder | Slices | Patients | Slices per patient (min / median / max) | Resolution | Foreground per slice (mean / median) |
|---|---:|---:|---|---|---|
| `data_LiTS` | 16,383 | 111 | 29 / 139 / 299 | 256 × 256 (all) | 6.9% / 6.3% |
| `test_LiTS` | 2,760 | 20 | 36 / 116 / 277 | 256 × 256 (all) | 7.4% / 6.5% |
| `data_LiTS_Tumor` | 5,948 | 99 | 3 / 35 / 245 | 256 × 256 (all) | 0.9% / 0.3% |
| `test_LiTS_Tumor` | 1,166 | 19 | 4 / 51 / 226 | 256 × 256 (all) | 1.4% / 0.5% |

Twelve training patients and one test patient have no tumor, so they appear
only in the liver datasets.

## 5. Output and reproduction

```
datasets/data_LiTS_CT/              raw Kaggle export (masks rescaled to 0/255) and CSVs
datasets/{data,test}_LiTS/          imgs/, masks/, mapping.csv
datasets/{data,test}_LiTS_Tumor/    imgs/, masks/, mapping.csv
mapping.csv: sample, patient, slice, width, height, foreground_fraction, split_group
```

Samples are numbered by patient and then by slice:

```bash
python scripts/prepare_lits.py
python data/splits.py --dataset LiTS
python data/splits.py --dataset LiTS_Tumor
python train.py --dataset LiTS --crop 256 --epochs 100 --experiment-name LiTSLiverBaseline
```

## Reference

P. Bilic et al. *The Liver Tumor Segmentation Benchmark (LiTS).* Medical
Image Analysis 84 (2023) 102680. doi:10.1016/j.media.2022.102680
