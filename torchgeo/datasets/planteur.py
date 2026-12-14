# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""PLANTEUR dataset."""

import json
import os
from collections.abc import Callable, Sequence
from typing import ClassVar, Literal

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from torch import Tensor

from .errors import DatasetNotFoundError
from .geo import NonGeoDataset
from .utils import Path, Sample, download_url, quantile_normalization


class PLANTEUR(NonGeoDataset):
    """PLANTEUR dataset.

    The `PLANTEUR <https://huggingface.co/datasets/allenai/planteur-benchmark>`__
    dataset is a dataset for time-series panoptic segmentation of agricultural parcels in the French overseas territories.
    It is the tropical/overseas counterpart to PASTIS.

    Dataset features:

    * 2,750 time-series with 10 m per pixel resolution (128x128 px)
    * 7 crop categories, 1 background category, 1 void category
    * semantic and instance annotations
    * 3 folds (1 = train, 4 = validation, 5 = test)
    * 8 Sentinel-2 bands
    * 2 Sentinel-1 RTC bands
    * 10 Landsat-8 Collection 2 Level-1 bands
    * 1 Landsat panchromatic B8 band

    Dataset classes:

    0   Background
    1   Meadow
    2   Fruits, vegetables, flowers
    3   Orchard
    4   Sugarcane
    5   Banana
    6   Pineapple
    7   Tropical tuber
    255 Void

    If you use this dataset in your research, please cite the following paper:

    ```
    @misc{planteur2026,
      title        = {PLANTEUR: A Crop-Type Segmentation Benchmark for Tropical Regions},
      author       = {Wolters, Piper and Tseng, Gabriel and Bastani, Favyen and Redmon, Joseph and
                      Zhang, Yawen and Sablon, Hadrien and Shah, Ando},
      year         = {2026},
      howpublished = {\\url{https://huggingface.co/datasets/allenai/planteur-benchmark}}
    }
    ```

    .. versionadded:: 0.11
    """

    classes = (
        'Background',  # all non-agricultural land
        'Meadow',
        'Fruits, vegetables, flowers',
        'Orchard',
        'Sugarcane',
        'Banana',
        'Pineapple',
        'Tropical tuber',
        'Void',  # for parcels mostly outside their patch
    )
    cmap = ListedColormap(
        np.array(
            [
                (0, 220, 234, 245),
                (1, 60, 207, 110),
                (2, 255, 176, 46),
                (3, 232, 67, 58),
                (4, 245, 229, 74),
                (5, 61, 165, 244),
                (6, 176, 114, 232),
                (7, 255, 127, 200),
            ]
        )
        / 255
    )
    directory = 'PLANTEUR'
    prefix: ClassVar[dict[str, str]] = {
        # raw RS data (as numpy)
        's2': os.path.join('DATA_S2', 'S2_'),
        's1': os.path.join('DATA_S1', 'S1_'),
        'ls': os.path.join('DATA_LS', 'LS_'),
        'ls_pan': os.path.join('DATA_LS_PAN', 'LSPAN_'),
        # per band mean/std estimated on train fold
        's2_train_stats': 'NORM_S2_patch.json',
        's1_train_stats': 'NORM_S1_patch.json',
        'ls_train_stats': 'NORM_LS_patch.json',
        'ls_pan_train_stats': 'NORM_LS_PAN_patch.json',
        # labels (8 classes + void)
        'semantic': os.path.join('ANNOTATIONS', 'TARGET_'),  # npy
        'semantic_gt': os.path.join('ANNOTATIONS_GEOTIFF', 'TARGET_'),  # GeoTIFF
        'instance': os.path.join(
            'INSTANCE_ANNOTATIONS', 'INSTANCES_'
        ),  # parcel/instance id
        # NB: other available but not mapped: instance zones and heatmap, embeddings,
        # few shot pixels splits, island based split, class balanced targets
        # See https://github.com/allenai/planteur-benchmark/blob/main/documentation/planteur-documentation.md
        # for a comprehensive list of available data
    }
    s2_bands: ClassVar[tuple[str, ...]] = (
        'B02',
        'B03',
        'B04',
        'B05',
        'B06',
        'B07',
        'B08',
        'B8A',
        'B11',
        'B12',
    )
    s1_bands: ClassVar[tuple[str, ...]] = ('VV', 'VH')
    ls_bands: ClassVar[tuple[str, ...]] = (
        'B1',
        'B2',
        'B3',
        'B4',
        'B5',
        'B6',
        'B7',
        'B9',
        'B10',
        'B11',
    )
    ls_pan_bands: ClassVar[tuple[str, ...]] = ('B8',)

    mode: Literal['semantic', 'instance']

    url_base: ClassVar[str] = (
        'https://huggingface.co/datasets/allenai/planteur-benchmark/resolve/'
        '51b74a91424e7dc9ea1fe0042390353658af8185/'
    )
    assets_paths: ClassVar[dict[str, list[str]]] = {
        'ANNOTATIONS': [f'TARGET_{_:d}.npy' for _ in range(2750)],
        'INSTANCE_ANNOTATIONS': [f'INSTANCES_{_:d}.npy' for _ in range(2750)],
        'DATA_S2': [f'S2_{_:d}.npy' for _ in range(2750)],
        'DATA_S1': [f'S1_{_:d}.npy' for _ in range(2750)],
        'DATA_LS': [f'LS_{_:d}.npy' for _ in range(2750)],
        'DATA_LS_PAN': [f'LSPAN_{_:d}.npy' for _ in range(2750)],
        '': [
            'metadata.geojson',
            'NORM_S2_patch.json',
            'NORM_S1_patch.json',
            'NORM_LS_patch.json',
            'NORM_LS_PAN_patch.json',
        ],
    }

    def __init__(
        self,
        root: Path = 'data',
        folds: Sequence[int] = (1, 4, 5),
        bands: Sequence[str] = s2_bands,
        norm: bool = True,
        mode: Literal['semantic', 'instance'] = 'semantic',
        transforms: Callable[[Sample], Sample] | None = None,
        download: bool = False,
    ) -> None:
        """Initialize a new PLANTEUR dataset instance.

        Args:
            root: root directory where dataset can be found
            folds: a sequence of integers specifying which of the 3
                dataset folds to include (1 = train, 4 = validation, 5 = test)
            bands: sequence of band names to load. Must be a non-empty subset of
                ``s2_bands``, ``s1_bands``, ``ls_bands``, or ``ls_pan_bands``. All bands
                 must come from the same sensor. Defaults to all S2 bands.
            norm: if true, images are standardised using pre-computed channel-wise means
                and standard deviations estimated on the train fold.
            mode: load semantic (semantic) or instance (instance) annotations
            transforms: a function/transform that takes input sample and its target as
                entry and returns a transformed version
            download: download the dataset if it doesn't exist locally

        Raises:
            DatasetNotFoundError: If dataset is not found or files are missing
        """
        # behavior inspired by https://github.com/allenai/planteur-benchmark/blob/main/code/dataloader.py

        assert set(folds) <= {1, 4, 5}, 'folds must be in {1, 4, 5}'

        assert mode in ['semantic', 'instance']
        self.mode = mode

        bands_set = set(bands)
        if not bands_set:
            raise ValueError('bands must not be empty')

        if bands_set <= set(self.s2_bands):
            self.image_key = 's2'
            all_bands: tuple[str, ...] = self.s2_bands
        elif bands_set <= set(self.s1_bands):
            self.image_key = 's1'
            all_bands = self.s1_bands
        elif bands_set <= set(self.ls_bands):
            self.image_key = 'ls'
            all_bands = self.ls_bands
        elif bands_set <= set(self.ls_pan_bands):
            self.image_key = 'ls_pan'
            all_bands = self.ls_pan_bands
        else:
            raise ValueError(
                f'bands must be a subset of one of s2_bands, s1_bands, ls_bands or ls_pan_bands - got {bands}'
            )
        self.bands = tuple(bands)
        self.band_indices = np.array([all_bands.index(b) for b in self.bands])

        self.root = root
        self.folds = folds
        self.norm = norm
        self.transforms = transforms
        self._verify(download)
        self.files = self._load_files()

    def __getitem__(self, index: int) -> Sample:
        """Return an index within the dataset.

        Args:
            index: index to return

        Returns:
            data and label at that index
        """
        image = self._load_image(index)
        if self.mode == 'semantic':
            mask = self._load_semantic_targets(index)
            sample = {'image': image, 'mask': mask}
        elif self.mode == 'instance':
            mask, boxes, labels = self._load_instance_targets(index)
            sample = {'image': image, 'mask': mask, 'bbox_xyxy': boxes, 'label': labels}

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

    def __len__(self) -> int:
        """Return the number of data points in the dataset.

        Returns:
            length of the dataset
        """
        return len(self.idxs)

    def _load_image(self, index: int) -> Tensor:
        """Load a single time-series.

        Args:
            index: index to return

        Returns:
            the time-series
        """
        path = self.files[index][self.image_key]
        array = np.load(path)[:, self.band_indices, :, :]

        if self.norm:
            array = (
                array - self._train_mean_per_band[None, :, None, None]
            ) / self._train_std_per_band[None, :, None, None]

        tensor = torch.from_numpy(array).float()
        return tensor

    def _load_semantic_targets(self, index: int) -> Tensor:
        """Load the target mask for a single image.

        Args:
            index: index to return

        Returns:
            the target mask
        """
        array = np.load(self.files[index]['semantic'])[0].astype(np.uint8)
        tensor = torch.from_numpy(array).long()
        return tensor

    def _load_instance_targets(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        """Load the instance segmentation targets for a single sample.

        Args:
            index: index to return

        Returns:
            the instance segmentation mask, box, and label for each instance
        """
        mask_array = np.load(self.files[index]['semantic'])[0]
        instance_array = np.load(self.files[index]['instance'])

        mask_tensor = torch.from_numpy(mask_array)
        instance_tensor = torch.from_numpy(instance_array)

        # Convert instance mask of N instances to N binary instance masks
        instance_ids = torch.unique(instance_tensor)
        # Exclude a mask for unknown/background
        instance_ids = instance_ids[instance_ids != 0]
        instance_ids = instance_ids[:, None, None]
        masks: Tensor = instance_tensor == instance_ids

        # Parse labels for each instance
        labels_list = []
        for mask in masks:
            label = mask_tensor[mask]
            label = torch.unique(label)[0]
            labels_list.append(label)

        # Get bounding boxes for each instance
        boxes_list = []
        for mask in masks:
            pos = torch.where(mask)
            xmin = torch.min(pos[1])
            xmax = torch.max(pos[1])
            ymin = torch.min(pos[0])
            ymax = torch.max(pos[0])
            boxes_list.append([xmin, ymin, xmax, ymax])

        masks = masks.to(torch.uint8)
        boxes = torch.tensor(boxes_list).to(torch.float)
        labels = torch.tensor(labels_list).to(torch.long)

        return masks, boxes, labels

    def _load_files(self) -> list[dict[str, str]]:
        """List the image and target files.

        Returns:
            list of dicts containing image and semantic/instance target file paths
        """
        metadata_fn = os.path.join(self.root, self.directory, 'metadata.geojson')
        gdf = gpd.read_file(metadata_fn)
        gdf = gdf[gdf['Fold'].isin(self.folds)]
        self.idxs = gdf['ID_PATCH'].tolist()

        for stats_file, satellite in (
            (os.path.join(self.root, self.directory, 'NORM_S2_patch.json'), 's2'),
            (os.path.join(self.root, self.directory, 'NORM_S1_patch.json'), 's1'),
            (os.path.join(self.root, self.directory, 'NORM_LS_patch.json'), 'ls'),
            (
                os.path.join(self.root, self.directory, 'NORM_LS_PAN_patch.json'),
                'ls_pan',
            ),
        ):
            if satellite != self.image_key:
                continue
            with open(stats_file) as f:
                d = json.load(f)
            self._train_mean_per_band = np.array(
                [d['Fold_1']['mean'][i] for i in self.band_indices]
            )
            self._train_std_per_band = np.array(
                [d['Fold_1']['mean'][i] for i in self.band_indices]
            )

        files = []
        for i in self.idxs:
            path = os.path.join(self.root, self.directory, '{}') + str(i) + '.npy'
            files.append(
                {
                    's2': path.format(self.prefix['s2']),
                    's1': path.format(self.prefix['s1']),
                    'ls': path.format(self.prefix['ls']),
                    'ls_pan': path.format(self.prefix['ls_pan']),
                    'semantic': path.format(self.prefix['semantic']),
                    'instance': path.format(self.prefix['instance']),
                }
            )
        return files

    def _download(self) -> None:
        for subdir, files in self.assets_paths.items():
            subdir_path = os.path.join(self.root, self.directory, subdir)
            if not os.path.exists(subdir_path):
                os.makedirs(subdir_path)
            for file in files:
                if not os.path.exists(os.path.join(subdir_path, file)):
                    url = self.url_base + '/' + subdir + '/' + file
                    download_url(url, subdir_path, filename=file)

    def _verify(self, download_if_missing: bool) -> None:
        """Verify the integrity of the dataset, and downloads it if instructed."""
        path = os.path.join(self.root, self.directory)
        if not os.path.exists(path):
            if download_if_missing:
                self._download()
            else:
                raise DatasetNotFoundError(self)

        for subdir, files in self.assets_paths.items():
            subdir_path = os.path.join(self.root, self.directory, subdir)
            if not os.path.exists(subdir_path):
                ex = DatasetNotFoundError(self)
                ex.add_note(f'missing directory: {subdir_path}')
                raise ex
            for file in files:
                if not os.path.exists(os.path.join(subdir_path, file)):
                    ex = DatasetNotFoundError(self)
                    ex.add_note(f'missing file: {subdir_path}/{file}')
                    raise ex

    def plot(
        self, sample: Sample, show_titles: bool = True, suptitle: str | None = None
    ) -> Figure:
        """Plot a sample from the dataset.

        Args:
            sample: a sample returned by :meth:`__getitem__`
            show_titles: flag indicating whether to show titles above each panel
            suptitle: optional string to use as a suptitle

        Returns:
            a matplotlib Figure with the rendered sample
        """
        # Keep the RGB bands and quantile-normalize each frame independently.
        rgb_frames = sample['image'][:, [2, 1, 0], :, :]
        rgb_frames = torch.stack(
            [quantile_normalization(frame) for frame in rgb_frames]
        )
        images = rgb_frames.numpy().transpose(0, 2, 3, 1)
        mask = sample['mask'].numpy()

        if self.mode == 'instance':
            label = sample['label']
            mask = label[mask.argmax(axis=0)].numpy()

        num_panels = 3
        showing_predictions = 'prediction' in sample
        if showing_predictions:
            predictions = sample['prediction'].numpy()
            num_panels += 1
            if self.mode == 'instance':
                predictions = predictions.argmax(axis=0)
                label = sample['prediction_labels']
                predictions = label[predictions].numpy()

        fig, axs = plt.subplots(1, num_panels, figsize=(num_panels * 4, 4))
        axs[0].imshow(images[0])
        axs[1].imshow(images[1])
        axs[2].imshow(mask, vmin=0, vmax=19, cmap=self.cmap, interpolation='none')
        axs[0].axis('off')
        axs[1].axis('off')
        axs[2].axis('off')
        if showing_predictions:
            axs[3].imshow(
                predictions, vmin=0, vmax=19, cmap=self.cmap, interpolation='none'
            )
            axs[3].axis('off')

        if show_titles:
            axs[0].set_title('Image 0')
            axs[1].set_title('Image 1')
            axs[2].set_title('Mask')
            if showing_predictions:
                axs[3].set_title('Prediction')

        if suptitle is not None:
            plt.suptitle(suptitle)
        return fig
