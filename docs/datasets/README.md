# Datasets

One document per dataset: its nature, what we noticed, the preparation
decisions, and the number and resolution of the samples. Each document is
also copied as `README.md` into the matching `datasets/` folders, which are
not tracked by Git. Regenerate the sample and resolution tables with
`python scripts/dataset_stats.py`.

| `--dataset` | Document | Modality | Pairs (train / held-out test) | Channels | Resolution |
|---|---|---|---|---:|---|
| `Carvana` | [Carvana.md](Carvana.md) | Car photos (not medical) | 5088 / – | 3 | 1918 × 1280 |
| `ISBI` | [ISBI.md](ISBI.md) | Electron microscopy | 30 / – | 1 | 512 × 512 |
| `ISIC` | [ISIC.md](ISIC.md) | Dermoscopy | 900 / 379 | 3 | 74 sizes, up to 4288 × 2848 |
| `Kvasir` | [Kvasir.md](Kvasir.md) | Colonoscopy | 1000 / – | 3 | 333 sizes, 332–1920 px wide |
| `BUSI` | [BUSI.md](BUSI.md) | Breast ultrasound | 647 / – | 1 | 545 sizes, 190–1048 px wide |
| `LiTS` | [LiTS.md](LiTS.md) | Abdominal CT, liver | 16,383 / 2,760 slices | 1 | 256 × 256 |
| `LiTS_Tumor` | [LiTS.md](LiTS.md) | Abdominal CT, liver tumor | 5,948 / 1,166 slices | 1 | 256 × 256 |
| `DSB2018` | [DSB2018.md](DSB2018.md) | Nuclei microscopy | 670 / – | 3 | 9 sizes, 256 × 256 to 1388 × 1040 |
