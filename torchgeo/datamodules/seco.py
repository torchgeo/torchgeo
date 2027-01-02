# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Seasonal Contrast datamodule."""

from typing import Any

import kornia.augmentation as K
import torch

from ..datasets import SeasonalContrastS2
from .geo import NonGeoDataModule

# Quantiles only recorded for RGB_BANDS:
#
# * https://github.com/ServiceNow/seasonal-contrast/blob/main/datasets/seco_dataset.py
#
# Can be calculated for ALL_BANDS using:
#
# * https://github.com/ServiceNow/seasonal-contrast/blob/main/datasets/seco_utils.py
#
# ImageNet normalization found in:
#
# * https://github.com/Lightning-Universe/lightning-bolts/blob/master/src/pl_bolts/transforms/dataset_normalizations.py
#
# The above seco_utils.py script can be modified to calculate mean/std after quantile normalization.
# The RGB values are then overwritten by the hard-coded defaults.
QUANTILES = {
    'min_q': {
        'B1': 1.0,
        'B2': 3.0,
        'B3': 2.0,
        'B4': 0.0,
        'B5': 0.0,
        'B6': 0.0,
        'B7': 0.0,
        'B8': 0.0,
        'B8A': 0.0,
        'B9': 0.0,
        'B11': 0.0,
        'B12': 0.0,
    },
    'max_q': {
        'B1': 83.0,
        'B2': 88.0,
        'B3': 103.0,
        'B4': 129.0,
        'B5': 143.0,
        'B6': 144.0,
        'B7': 148.0,
        'B8': 152.0,
        'B8A': 150.0,
        'B9': 157.0,
        'B11': 174.0,
        'B12': 161.0,
    },
    'mean': {
        'B1': 0.245,
        'B2': 0.406,
        'B3': 0.456,
        'B4': 0.485,
        'B5': 0.361,
        'B6': 0.434,
        'B7': 0.455,
        'B8': 0.458,
        'B8A': 0.472,
        'B9': 0.459,
        'B11': 0.427,
        'B12': 0.377,
    },
    'std': {
        'B1': 0.314,
        'B2': 0.225,
        'B3': 0.224,
        'B4': 0.229,
        'B5': 0.269,
        'B6': 0.253,
        'B7': 0.252,
        'B8': 0.251,
        'B8A': 0.250,
        'B9': 0.248,
        'B11': 0.257,
        'B12': 0.265,
    },
}


class SeasonalContrastS2DataModule(NonGeoDataModule):
    """LightningDataModule implementation for the Seasonal Contrast dataset.

    .. versionadded:: 0.5
    """

    def __init__(
        self, batch_size: int = 64, num_workers: int = 0, **kwargs: Any
    ) -> None:
        """Initialize a new SeasonalContrastS2DataModule instance.

        Args:
            batch_size: Size of each mini-batch.
            num_workers: Number of workers for parallel data loading.
            **kwargs: Additional keyword arguments passed to
                :class:`~torchgeo.datasets.SeasonalContrastS2`.
        """
        super().__init__(SeasonalContrastS2, batch_size, num_workers, **kwargs)

        bands = kwargs.get('bands', SeasonalContrastS2.rgb_bands)
        seasons = kwargs.get('seasons', 1)

        min_q = torch.tensor([QUANTILES['min_q'][b] for b in bands])
        max_q = torch.tensor([QUANTILES['max_q'][b] for b in bands])
        mean = torch.tensor([QUANTILES['mean'][b] for b in bands])
        std = torch.tensor([QUANTILES['std'][b] for b in bands])

        if seasons == 1:
            self.aug = K.AugmentationSequential(
                K.Normalize(mean=min_q, std=max_q - min_q),
                # Included in SSL tasks
                # K.RandomResizedCrop((224, 224), scale=(0.2, 1.0)),
                K.Normalize(mean=mean, std=std),
                data_keys=None,
                keepdim=True,
            )
        else:
            self.aug = K.AugmentationSequential(
                K.VideoSequential(
                    K.Normalize(mean=min_q, std=max_q - min_q),
                    # Included in SSL tasks
                    # K.RandomResizedCrop((224, 224), scale=(0.2, 1.0)),
                    K.Normalize(mean=mean, std=std),
                ),
                data_keys=None,
                keepdim=True,
            )

    def setup(self, stage: str) -> None:
        """Set up datasets.

        Args:
            stage: Either 'fit', 'validate', 'test', or 'predict'.
        """
        self.dataset = SeasonalContrastS2(**self.kwargs)
