# ISBI (ISBI 2012 EM segmentation)

Selected with `--dataset ISBI`.

## Nature of the dataset

These are the 30 training images of the ISBI 2012 challenge *Segmentation of
neuronal structures in EM stacks* (Arganda-Carreras et al., 2015). Each image
is a 512 × 512 section from serial-section transmission electron microscopy
(ssTEM) of the ventral nerve cord of a *Drosophila* first-instar larva. The
masks separate cell interiors (white) from the **cell membranes** (black).
The original U-Net paper (Ronneberger et al., 2015) introduced the
architecture on this dataset.

Two consequences matter when you read the metrics:

- **The foreground is the cell interior**, not the membrane. White covers
  about 78% of every mask, so the Dice on ISBI is high and mostly measures
  how well the thin membranes are left out.
- **The dataset is tiny.** With 30 images, a 10% validation split is only 3
  images, so validation scores vary a lot from one split to another.

## Format

- `imgs/sample_XXXXXX.jpg` (grayscale, 1 input channel) and
  `masks/sample_XXXXXX.jpg`.
- The masks are stored as JPEG, so they contain compression artifacts. The
  data loader thresholds them at 127.5.
- The split is the ordinary seeded random split. The 5 saved folds are in
  `splits/ISBI/`.

## Samples and resolution

| Pairs | Resolution | Foreground (cell interior) per mask (mean / min / max) |
|---:|---|---|
| 30 | 512 × 512 (all) | 78.0% / 73.0% / 83.2% |

## References

- I. Arganda-Carreras et al. *Crowdsourcing the creation of image
  segmentation algorithms for connectomics.* Frontiers in Neuroanatomy 9
  (2015) 142. doi:10.3389/fnana.2015.00142
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for
  Biomedical Image Segmentation.* MICCAI 2015. arXiv:1505.04597
