# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""CropHarvest datamodule."""

from typing import Any

import torch
from torch.utils.data import random_split

from ..datasets import CropHarvest
from .geo import NonGeoDataModule


class CropHarvestDataModule(NonGeoDataModule):
    """LightningDataModule implementation for the CropHarvest dataset.

    .. versionadded:: 0.11
    """

    def __init__(
        self,
        batch_size: int = 64,
        val_split_pct: float = 0.2,
        test_split_pct: float = 0.2,
        num_workers: int = 0,
        **kwargs: Any,
    ) -> None:
        """Initialize a new CropHarvestDataModule instance.

        Args:
            batch_size: Size of each mini-batch.
            val_split_pct: Percentage of the dataset to use as a validation set.
            test_split_pct: Percentage of the dataset to use as a testing set.
            num_workers: Number of workers for parallel data loading.
            **kwargs: Additional keyword arguments passed to
                :class:`~torchgeo.datasets.CropHarvest`.
        """
        super().__init__(CropHarvest, batch_size, num_workers, **kwargs)
        self.val_split_pct = val_split_pct
        self.test_split_pct = test_split_pct

    def setup(self, stage: str) -> None:
        """Set up datasets and samplers.

        Args:
            stage: Either 'fit', 'validate', 'test', or 'predict'.
        """
        dataset = CropHarvest(**self.kwargs)
        generator = torch.Generator().manual_seed(0)
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            dataset,
            [
                1 - self.val_split_pct - self.test_split_pct,
                self.val_split_pct,
                self.test_split_pct,
            ],
            generator,
        )
