"""Datasets known to the project and their input channels.

Each dataset lives in datasets/data_<name>/{imgs,masks}. To add one, prepare it
in that layout (see scripts/prepare_*.py) and add an entry here; the --dataset
choices of train.py, test.py and the quantization scripts come from this table.
"""

# name -> number of image channels the model receives
DATASET_CHANNELS = {
    "Carvana": 3,
    "ISBI": 1,
    "ISIC": 3,
    "Kvasir": 3,
    "BUSI": 1,  # grayscale ultrasound (converted from 3 identical channels)
    "LiTS": 1,  # CT slices, liver target
    "LiTS_Tumor": 1,  # CT slices, tumor target
    "DSB2018": 3,  # nuclei microscopy (fluorescence and stained brightfield)
}

DATASET_NAMES = tuple(DATASET_CHANNELS)


def input_channels(dataset_name):
    """Number of input channels for a dataset name."""
    try:
        return DATASET_CHANNELS[dataset_name]
    except KeyError:
        raise ValueError(f"Unknown dataset {dataset_name!r}; choose from {DATASET_NAMES}") from None
