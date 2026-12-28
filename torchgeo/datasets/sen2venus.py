# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""SEN2VENµS v2 dataset."""

import csv
import os
from collections.abc import Callable, Sequence
from typing import ClassVar, Literal

import matplotlib.pyplot as plt
import rasterio
from matplotlib.figure import Figure
from torch import Tensor

from .errors import DatasetNotFoundError
from .geo import NonGeoDataset
from .utils import (
    Path,
    Sample,
    array_to_tensor,
    check_integrity,
    download_url,
    extract_archive,
    quantile_normalization,
)


class SEN2VENUS(NonGeoDataset):
    """SEN2VENµS v2 dataset for Sentinel-2 super-resolution.

    `SEN2VENµS <https://zenodo.org/records/14603764>`__ pairs same-day,
    spatially registered Sentinel-2 and VENµS surface reflectance patches.
    The 10 m inputs contain B2, B3, B4, B8; the 20 m inputs contain B5, B6,
    B7, B8A. Each group has its own four-channel VENµS reference at 5 m.
    Optional Sentinel-2 B11 and B12 inputs are available at 20 m, without
    a VENµS reference.

    The published patch sizes are 128 x 128 (10 m), 64 x 64 (20 m), and
    256 x 256 (5 m). Signed 16-bit pixel values are divided by 10000 and
    returned as float32 tensors. Negative reflectances are preserved.
    Band names refer to the Sentinel-2 equivalents of the VENµS channels.

    Sentinel-2 images use the Etalab Open Licence 2.0,
    VENµS images use CC BY-NC 4.0, and the remaining files use CC BY 4.0.

    If you use this dataset in your research, please cite the following entries:

    * https://doi.org/10.5281/zenodo.14603764
    * https://doi.org/10.3390/data7070096

    .. versionadded:: 0.11.0
    """

    url = 'https://zenodo.org/records/14603764/files/{}.zip?download=1'
    # md5 checksums of the region archives in zenodo
    # refs: https://developers.zenodo.org/ zenodo API, https://zenodo.org/api/records/14603764 for checksum
    md5s: ClassVar[dict[str, str]] = {
        'LERIDA-1': '7a6951f1c29a0eb61ab05e137bfbf5ea',
        'MAD-AMBO': '1acd0359cb65c21490beb7a835581e42',
        'NARYN': '7c7e63cec125dad00f5b61bb4082d90f',
        'BENGA': '78fca1574a71fb98d0c631fec8019c03',
        'FR-BIL': 'ba5e37e45f7ec6fb0a261386609e909f',
        'FR-LAM': '73f4eb6a322fd14ffac371dd0202ba18',
        'K34-AMAZ': '19fdf2eac804fd9314393f26b6f3c62e',
        'SO1': '9e5a6e161774fa75e4fb48d0a08e5f9b',
        'SO2': '69b47a2618c902287047174b461d9d18',
        'SUDOUE-2': '416dcc0a2892c36f3567217ac70cf7ff',
        'JAM2018': '556b325631af667469058947b3bc91be',
        'KUDALIAR': '5e80cb602de2c51f3a6fb3bd69c9ce1c',
        'SUDOUE-5': 'f8f754a954f0d99bee1fc8b71ce8d466',
        'SUDOUE-3': '877d6ee65c264b4fdfff917235a25efd',
        'SUDOUE-4': 'ade5b9a74cb3360f864d525a664821d4',
        'SUDOUE-6': '47a2a0dc11f29f6a145cdd301c6c576b',
        'BAMBENW2': 'a61e7fe0da5ea5def9053083478cd4e8',
        'ESGISB-2': '65b5dab4e25c105edc7c54f43d103766',
        'ESGISB-3': 'c973683f0fb354e7fb0126af7b30533e',
        'ES-LTERA': '2a1ea3a6fc1627fc865e83bea9c535b7',
        'ESTUAMAR': '422713627defb78ee519eff2dc6537c3',
        'FGMANAUS': '8b8e2bf764721c8b4a4ee88c76d3ca96',
        'FR-LQ1': 'bf2933619a1aa27308a3b5f63757f7ca',
        'ALSACE': 'a5e7d8529843c24a1ee8fd9bb6ba83b1',
        'ANJI': '99c1cd576f15e7b5f2ab12fcf5fb52ba',
        'ES-IC3XG': 'deafdf545acd6ed0ddf868ce623d5d31',
        'ESGISB-1': '96c9b62f28f2699aa11badb5adf7d38a',
        'ATTO': '5fd54493f9af08171a5efaafa1f80bec',
        'ARM': 'e053ca18e6c7560fb4c3ac5d96895e4e',
    }
    # get all region names from the checksum dictionary
    all_regions = tuple(md5s)
    bands_by_resolution: ClassVar[dict[int, tuple[str, ...]]] = {
        10: ('B2', 'B3', 'B4', 'B8'),
        20: ('B5', 'B6', 'B7', 'B8A'),
    }
    # bands with a 5 m VENuS reference
    all_bands = bands_by_resolution[10] + bands_by_resolution[20]
    # Sentinel2 SWIR bands, no VENuS reference for SWIR
    swir_bands = ('B11', 'B12')

    def __init__(
        self,
        root: Path = 'data',
        resolution: Literal[10, 20] = 10,
        regions: Sequence[str] = all_regions,
        bands: Sequence[str] | None = None,
        swir: bool = False,
        transforms: Callable[[Sample], Sample] | None = None,
        download: bool = False,
        checksum: bool = True,
    ) -> None:
        """Initialize the SEN2VENµS v2 dataset.

        Args:
            root: Directory containing the region folders.
            resolution: Sentinel-2 resolution in meters (10 or 20).
            regions: Regions to load, in the desired order.
            bands: Bands to load, in the desired channel order.
                Defaults to all four bands for the selected resolution.
            swir: Include the SWIR bands B11 and B12 at 20 m resolution.
            transforms: Function applied to each sample.
            download: Download missing region archives if needed.
            checksum: Verify MD5 before extracting region archives.

        Raises:
            AssertionError: If *resolution*, *regions*, or *bands* are invalid.
            DatasetNotFoundError: If dataset is not found and *download* is False.
        """
        assert resolution in self.bands_by_resolution, 'resolution must be 10 or 20'
        available_bands = self.bands_by_resolution[resolution]

        self.root = os.path.abspath(os.path.expanduser(root))
        self.resolution = resolution
        self.regions = regions
        self.bands = available_bands if bands is None else bands
        self.swir = swir
        self.transforms = transforms
        self.download = download
        self.checksum = checksum

        assert set(self.regions) <= set(self.all_regions), (
            f'Invalid regions: {regions}, please choose from {self.all_regions}'
        )
        assert set(self.bands) <= set(available_bands), (
            f'Invalid bands at {resolution} m: {bands}, please choose from {available_bands}'
        )

        # column names in the official index.csv
        if resolution == 10:
            self.lr_column = 'b2b3b4b8_10m'
            self.hr_column = 'b2b3b4b8_05m'
        else:
            self.lr_column = 'b5b6b7b8a_20m'
            self.hr_column = 'b5b6b7b8a_05m'

        # rasterio uses band numbers starting at 1, not 0...
        self.band_indices = []
        for band in self.bands:
            band_index = available_bands.index(band) + 1
            self.band_indices.append(band_index)

        # store image paths first and read the images only when needed
        self.files: list[tuple[str, ...]] = []
        self._verify()

    def __getitem__(self, index: int) -> Sample:
        """Return the LR and HR images, and optionally the SWIR image."""
        paths = self.files[index]
        sample: Sample = {
            'image_lr': self._load_tiff(paths[0], self.band_indices),
            'image_hr': self._load_tiff(paths[1], self.band_indices),
        }

        if self.swir:
            sample['image_swir'] = self._load_tiff(paths[2], [1, 2])  # B11, B12

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

    def _load_tiff(self, path: str, indices: list[int]) -> Tensor:
        """Read selected bands from tiff files and convert pixel values to reflectance."""
        with rasterio.open(path) as src:
            data = src.read(indices)  # only selected bands

        # convert to float32 reflectance values without clipping
        image = array_to_tensor(data).float() / 10_000
        return image

    def __len__(self) -> int:
        """Return the number of paired patches."""
        return len(self.files)

    def _verify(self) -> None:
        """Verify and prepare each region separately."""
        for region in self.regions:
            if not os.path.exists(os.path.join(self.root, region, 'index.csv')):
                self._prepare_region(region)

            self.files.extend(self._load_region(region))

    def _prepare_region(self, region: str) -> None:
        """Download the region archive if it is missing, and extract it."""
        # the path to the outer zip file
        filename = f'{region}.zip'
        archive = os.path.join(self.root, filename)

        # the official md5 only when checksum is enabled
        md5 = None
        if self.checksum:
            md5 = self.md5s[region]

        if not os.path.exists(archive):
            if not self.download:
                raise DatasetNotFoundError(self)
            download_url(self.url.format(region), self.root, filename=filename, md5=md5)
        # check the outer zip before extracting it
        elif not check_integrity(archive, md5):
            raise RuntimeError(f'Archive {archive} corrupted')

        extract_archive(archive, self.root)

    def _load_region(self, region: str) -> list[tuple[str, ...]]:
        """Read the paired image paths of a region from its index.csv."""
        directory = os.path.join(self.root, region)
        columns = [self.lr_column, self.hr_column]
        if self.swir:
            columns.append('b11b12_20m')

        files = []
        index_path = os.path.join(directory, 'index.csv')

        with open(index_path, newline='') as file:
            # index.csv uses tabs to separate columns
            reader = csv.DictReader(file, delimiter='\t')

            for row in reader:  # each row contains paths to the paired images
                paths = []
                for column in columns:
                    entry = row[column]
                    # read tiffs directly from the zip using GDAL
                    paths.append(f'/vsizip/{directory}/{entry}')
                files.append(tuple(paths))

        return files

    def plot(
        self, sample: Sample, show_titles: bool = True, suptitle: str | None = None
    ) -> Figure:
        """Plot the LR, HR, optional SWIR and prediction images."""
        keys = ['image_lr', 'image_hr']
        titles = [f'Sentinel-2 ({self.resolution} m)', 'VENuS (5 m)']
        if self.swir:
            keys.append('image_swir')
            titles.append('Sentinel-2 B11 (20 m)')
        if 'prediction' in sample:
            keys.append('prediction')
            titles.append('Prediction')

        # prefer RGB when available
        channels = [0, 1, 2]
        if all(band in self.bands for band in ('B4', 'B3', 'B2')):
            channels = [
                self.bands.index('B4'),
                self.bands.index('B3'),
                self.bands.index('B2'),
            ]

        n_images = len(keys)
        fig, axes = plt.subplots(1, n_images, figsize=(5 * n_images, 5))

        for ax, key, title in zip(axes, keys, titles):
            image = sample[key].detach().cpu()

            # show only the first band of SWIR images and small band selections
            if key == 'image_swir' or len(self.bands) < 3:
                image = image[0]
            else:
                image = image[channels].permute(1, 2, 0)

            # normalization, only for display
            image = quantile_normalization(image)
            ax.imshow(image, cmap='gray')
            ax.axis('off')
            if show_titles:
                ax.set_title(title)

        if suptitle is not None:
            fig.suptitle(suptitle)

        return fig
