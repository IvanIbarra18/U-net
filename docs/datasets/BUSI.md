# BUSI: preparation notes

This document records how the Breast Ultrasound Images dataset (BUSI) was
converted for this project, and why. The conversion is done by
`scripts/prepare_busi.py`; the dataset is selected with `--dataset BUSI`.

## 1. The dataset

BUSI was published by Al-Dhabyani et al. [1]. It contains breast ultrasound
scans acquired in 2018 at Baheya Hospital (Cairo, Egypt) with LOGIQ E9
scanners. According to the dataset description, there are 780 images from
about 600 female patients. The images are PNG files of about 500 × 500
pixels.

The dataset is organized in three folders, `normal`, `benign` and
`malignant`. The authors released it for two tasks at the same time:
classification, where the folder is the label, and lesion segmentation,
where each image has a ground-truth mask drawn by radiologists. Our copy has
the following content:

| Class | Images | Mask files | Notes |
|---|---:|---:|---|
| benign | 437 | 454 | 16 images have 2–3 masks (several lesions) |
| malignant | 210 | 211 | 1 image has 2 masks |
| normal | 133 | 132 | all masks are empty; `normal (57).png` has no mask |

## 2. Preparation decisions

### 2.1 Task: binary lesion segmentation

The model predicts lesion versus background. When an image has several mask
files (`X_mask.png`, `X_mask_1.png`, ...), they are merged with a pixel-wise
OR into one binary mask, so every annotated lesion counts as foreground. This
applies to 17 images. The class (benign or malignant) is not a segmentation
target. It is kept in `mapping.csv` so that the split can be stratified and
the results can be reported per class.

### 2.2 The normal class is left out

The 133 normal images contain no lesion, so their ground truth is an empty
mask. We exclude them from the segmentation dataset, for two reasons:

1. **There is nothing to segment.** The goal of the experiments is to measure
   how well, and how robustly under quantization, the network delineates a
   lesion. Normal images do not test that ability.
2. **They distort the Dice score.** Our Dice uses +1 smoothing. On an empty
   ground truth, an empty prediction scores 1.0, and a prediction with a few
   false-positive pixels scores close to 0. With 133 such images (17% of the
   dataset), the mean Dice would mostly reflect how often the network
   predicts nothing, rather than the quality of its lesion contours. This
   would also make comparisons between numerical formats harder to
   interpret.

Excluding the normal images is the usual practice for BUSI segmentation. It
leaves 647 images: 437 benign and 210 malignant. For example:

- DBU-Net (PLOS ONE, 2023) [3] removes the normal images because they have no
  lesion masks, and uses the 647 benign and malignant images.
- A semi-supervised BUS segmentation framework [4] uses the 647 abnormal
  images only, explicitly "following prior works".
- A patient-leakage-aware breast ultrasound benchmark [7] excludes normal
  images from its primary segmentation endpoint and uses them only in an
  auxiliary lesion-versus-normal analysis.

The normal images can be prepared separately with
`python scripts/prepare_busi.py --include-normal --output datasets/data_BUSI_with_normal`.
That is the right setting for a later false-positive analysis, but it is not
used in the main experiments.

### 2.3 Conversion to one grayscale channel

Ultrasound is a grayscale modality. The BUSI files, however, are stored as
3-channel RGB PNGs in which the three channels are identical for almost all
images. We convert every image formally to a single channel (PIL mode `L`),
and the network is built with one input channel (`data/registry.py`), as for
ISBI. Reasons:

- It is faithful to the modality: the three channels carry no extra
  information.
- The input tensor is three times smaller in memory, on transfer to the GPU,
  and in the first convolution.
- The first convolution then learns a filter over one channel instead of
  three copies of the same channel.

For pixels with R = G = B, the conversion is exact: PIL's luminance weights
sum to 1, so the gray value is unchanged. In 15 of the 647 images (12 benign,
3 malignant), the channels are not fully identical, probably because of
colored on-screen annotations. For these images, the conversion is the
standard luminance weighting. They are marked with `was_color = 1` in
`mapping.csv`.

### 2.4 More images than patients, and duplicate images

**Images per patient.** The dataset has about 780 images from about 600
patients [1], so some patients contribute more than one image. Patient
identifiers are not released, so we cannot tell which images belong to the
same patient. As a result, a patient-level split, which is the proper
protection against leakage, is not possible for BUSI. This is a limitation
of the dataset and must be stated when reporting results.

**Duplicate images.** BUSI is known to contain duplicated and near-duplicated
images:

- A letter to the editor of Data in Brief [2] reports that about 19% of the
  images (155) are copies of other images. It also reports that more than 8%
  (70) show structures other than the breast, such as the axilla.
- Later analyses report that duplicates sometimes carry different
  annotations [5]. Under a random image-level split, about a third of the
  test images can have a duplicate in the training set [6], which inflates
  the reported scores.

We detect duplicate candidates in `prepare_busi.py` in two ways:

- **Exact pixel copies:** identical MD5 hashes of the grayscale pixels.
- **Near-duplicates:** a 64-bit difference hash, with images whose hashes
  differ in at most 4 bits treated as near-duplicates.

The candidates are joined into groups (union-find). Among the 647 images,
228 images fall into 106 groups. Visual inspection of a sample of groups
confirmed real duplicates: the same scan with a slightly different crop, or
with and without caliper marks. Six groups mix benign and malignant images,
which is consistent with the annotation inconsistencies reported in [5]. The
detection is a heuristic and may miss duplicates that were transformed more
strongly.

We **keep** the duplicates but **group** them. Each sample has a
`split_group` in `mapping.csv` (its duplicate group, or its own name), and
`data/splits.py` never places one group on both sides of the
train/validation split. The split is also stratified by class
(`split_stratum`), so validation keeps the benign/malignant proportion of
the dataset (about 32% malignant). This applies to the default random split
(`--seed`) and to the saved folds in `splits/BUSI/`.

Removing the duplicates instead of grouping them would also be defensible.
Grouping keeps all annotated data for training while preventing the main
source of leakage.

### 2.5 Image sizes

Widths range from 190 to 1048 pixels and heights from 324 to 719 pixels; 452
of the 647 images have a side shorter than 512 pixels. The training random
crop (`DoubleRandomCrop`) now zero-pads samples that are smaller than the
crop size. Zero is black in the image and background in the mask. Samples
larger than the crop are unaffected. Validation and test use the full image
without cropping.

## 3. Samples and resolution

| Class | Pairs | Lesion area per image (mean) |
|---|---:|---|
| benign | 437 | 6.9% |
| malignant | 210 | 14.7% |
| **total** | **647** | 9.4% (median 5.8%, min 0.28%, max 56.3%) |

All images are 1-channel PNG files, and no mask is empty. The scans were
cropped individually, so almost every image has its own size: there are 545
distinct resolutions among 647 images (widths 190–1048 px, heights
324–719 px). The most common ones:

| Resolution (W × H) | Samples |
|---|---:|
| 557 × 465 | 6 |
| 564 × 469 | 4 |
| 562 × 471 | 3 |
| 556 × 467 | 3 |
| 557 × 471 | 3 |
| 777 × 578 | 3 |
| 772 × 574 | 3 |
| 562 × 470 | 3 |
| 537 other resolutions | 619 |

## 4. Output and reproduction

```
datasets/data_BUSI_raw/          original download (benign/, malignant/, normal/)
datasets/data_BUSI/imgs/         sample_000000.png ... sample_000646.png (1 channel)
datasets/data_BUSI/masks/        sample_000000.png ... (binary, 0/255)
datasets/data_BUSI/mapping.csv   sample, class, original_file, num_lesion_masks,
                                 width, height, was_color, foreground_fraction,
                                 duplicate_group, split_group, split_stratum
splits/BUSI/                     5 saved grouped and stratified 90/10 folds
```

Samples are numbered by class (benign first, then malignant) and by the
number in the original file name, so the preparation is reproducible:

```bash
python scripts/prepare_busi.py
python data/splits.py --dataset BUSI --folds 5 --validation 10 --seed 42
python train.py --dataset BUSI --epochs 100 --experiment-name BUSIBaseline
```

## References

The statements attributed to [2]–[7] were collected from these sources
during dataset preparation. Check them against the full texts before citing
them in a publication.

1. W. Al-Dhabyani, M. Gomaa, H. Khaled, A. Fahmy. *Dataset of breast
   ultrasound images.* Data in Brief 28 (2020) 104863.
   doi:10.1016/j.dib.2019.104863. https://pubmed.ncbi.nlm.nih.gov/31867417/
2. *Letter to the Editor. Re: "Dataset of breast ultrasound images by W.
   Al-Dhabyani, M. Gomaa, H. Khaled & A. Fahmy, Data in Brief, 2020, 28,
   104863".* Data in Brief (2023). https://pmc.ncbi.nlm.nih.gov/articles/PMC10293973/
3. *DBU-Net: Dual branch U-Net for tumor segmentation in breast ultrasound
   images.* PLOS ONE (2023). doi:10.1371/journal.pone.0293615.
   https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0293615
4. *A Semi-Supervised Framework for Breast Ultrasound Segmentation with
   Training-Free Pseudo-Label Generation and Label Refinement.* arXiv:2603.06167.
   https://arxiv.org/abs/2603.06167
5. *Towards Trustworthy Breast Tumor Segmentation in Ultrasound using Monte
   Carlo Dropout and Deep Ensembles for Epistemic Uncertainty Estimation.*
   arXiv:2508.17768. https://arxiv.org/abs/2508.17768
6. *Adaptive Bidirectional Task Interaction for Joint Segmentation and
   Classification of Breast Ultrasound.* arXiv:2603.01295.
   https://arxiv.org/abs/2603.01295
7. *Breast Ultrasound AI Under Dataset Shift: A Patient-Leakage-Aware
   Benchmark.* https://pmc.ncbi.nlm.nih.gov/articles/PMC13206445/
