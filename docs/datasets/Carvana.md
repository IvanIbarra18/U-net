# Carvana

Selected with `--dataset Carvana`.

## Nature of the dataset

Carvana is **not a medical dataset**. It comes from the Kaggle *Carvana Image
Masking Challenge* (2017). The images are studio photographs of cars, taken
on a turntable from 16 fixed angles per car, and the masks separate the car
from the background. Our folder holds the 5088 training images of the
challenge (318 cars × 16 views). The task is easy and very regular: every
image has the same size, a single centered object and a clean background.
That makes it a convenient benchmark for speed, memory and numerical
precision, because accuracy differences between configurations are small and
stable.

## Format

- `imgs/sample_XXXXXX.jpg` (RGB, 3 input channels) and
  `masks/sample_XXXXXX.gif` (binary).
- The split is the ordinary seeded random split. The 5 saved folds are in
  `splits/Carvana/`. All 16 views of one car are close to each other, and the
  random split does not group them by car. This is acceptable for a
  benchmark, but it makes validation scores optimistic.

## Samples and resolution

| Pairs | Resolution | Car area per image (mean / median / min / max) |
|---:|---|---|
| 5088 | 1918 × 1280 (all) | 21.1% / 20.8% / 8.8% / 41.0% |

## Reference

Kaggle, *Carvana Image Masking Challenge* (2017).
https://www.kaggle.com/c/carvana-image-masking-challenge
