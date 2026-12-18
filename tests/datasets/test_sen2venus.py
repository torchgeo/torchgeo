# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import shutil
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pytest
import rasterio
import torch
from _pytest.fixtures import SubRequest
from pytest import MonkeyPatch
from torch import nn

from torchgeo.datasets import SEN2VENUS, DatasetNotFoundError

DATA = Path('tests/data/sen2venus')
REGIONS = ('FGMANAUS', 'FR-LQ1')


class TestSEN2VENUS:
    @pytest.fixture(autouse=True)
    def fake_file_info(self, monkeypatch: MonkeyPatch) -> None:
        md5s = {
            'FGMANAUS': '025a4dd3a15ad968b846499e0432954b',
            'FR-LQ1': '371775e32faf85ce7e0bf0bb9f3c8257',
        }
        monkeypatch.setattr(SEN2VENUS, 'url', str(DATA / '{}.zip'))
        monkeypatch.setattr(SEN2VENUS, 'md5s', md5s)

    @pytest.fixture(params=[(10, False), (10, True), (20, False), (20, True)])
    def dataset(self, tmp_path: Path, request: SubRequest) -> SEN2VENUS:
        resolution, swir = request.param
        return SEN2VENUS(
            root=tmp_path,
            resolution=resolution,
            regions=REGIONS,
            swir=swir,
            transforms=nn.Identity(),
            download=True,
            checksum=True,
        )

    def test_getitem(self, dataset: SEN2VENUS) -> None:
        sample = dataset[0]
        assert isinstance(sample, dict)

        for image in sample.values():
            assert isinstance(image, torch.Tensor)
            assert image.dtype == torch.float32

        # all synthetic patches cover the same 80 m square
        size = 80 // dataset.resolution
        assert sample['image_lr'].shape == (4, size, size)
        assert sample['image_hr'].shape == (4, 16, 16)

        if dataset.swir:
            assert sample['image_swir'].shape == (2, 4, 4)
        else:
            assert 'image_swir' not in sample

        # select two bands but in reverse order
        selected = SEN2VENUS(
            root=dataset.root,
            resolution=dataset.resolution,
            regions=REGIONS,
            bands=[dataset.bands[3], dataset.bands[0]],
            swir=dataset.swir,
        )
        selected_sample = selected[0]
        for key in ('image_lr', 'image_hr'):
            assert torch.equal(selected_sample[key], sample[key][[3, 0]])

        if dataset.swir:
            # SWIR uses its own fixed bands, B11 and B12.
            assert torch.equal(selected_sample['image_swir'], sample['image_swir'])

    def test_pairing(self, dataset: SEN2VENUS) -> None:
        group = 'b2b3b4b8' if dataset.resolution == 10 else 'b5b6b7b8a'
        # for each requested region, index.csv lists patches by date, then ID
        patches = product(REGIONS, ('2019-07-27', '2019-12-04'), (0, 7))
        for index, (region, date, patch) in enumerate(patches):
            lr, hr = dataset.files[index][:2]
            name = f'{region}_{patch}_{date}_21MTT'
            assert Path(lr).name == f'{name}_{group}_{dataset.resolution}m.tif'
            assert Path(hr).name == f'{name}_{group}_05m.tif'

            images = [('image_lr', lr), ('image_hr', hr)]
            if dataset.swir:
                swir = dataset.files[index][2]
                assert Path(swir).name == f'{name}_b11b12_20m.tif'
                images.append(('image_swir', swir))

            # compare the reflectance values with the original tiffs
            sample = dataset[index]
            for key, path in images:
                with rasterio.open(path) as src:
                    expected = torch.from_numpy(src.read()).float() / 10_000
                assert torch.equal(sample[key], expected)

    def test_len(self, dataset: SEN2VENUS) -> None:
        assert len(dataset) == 8

    def test_invalid_resolution(self) -> None:
        with pytest.raises(ValueError, match='resolution must be 10 or 20'):
            SEN2VENUS(resolution=5)  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize('regions', [[], ['FGMANAUS', 'UNKNOWN']])
    def test_invalid_regions(self, regions: list[str]) -> None:
        with pytest.raises(ValueError, match='Select at least one valid region'):
            SEN2VENUS(regions=regions)

    @pytest.mark.parametrize('bands', [[], ['B2', 'B5']])
    def test_invalid_bands(self, bands: list[str]) -> None:
        # B5 is only available at 20 m
        with pytest.raises(ValueError, match='Select valid bands'):
            SEN2VENUS(resolution=10, bands=bands)

    def test_already_downloaded(self, dataset: SEN2VENUS) -> None:
        loaded = SEN2VENUS(root=dataset.root, regions=REGIONS)
        assert len(loaded) == 8

    def test_not_yet_extracted(self, tmp_path: Path) -> None:
        shutil.copy(DATA / 'FGMANAUS.zip', tmp_path)
        dataset = SEN2VENUS(root=tmp_path, regions=['FGMANAUS'])
        assert len(dataset) == 4

    def test_missing_inner_archive(self, tmp_path: Path) -> None:
        # simulate a partial extraction with only the region index in place
        archive = shutil.copy(DATA / 'FGMANAUS.zip', tmp_path)
        with ZipFile(archive) as region:
            region.extract('FGMANAUS/index.csv', tmp_path)

        dataset = SEN2VENUS(root=tmp_path, regions=['FGMANAUS'])
        assert dataset[0]['image_lr'].shape == (4, 8, 8)

    def test_not_downloaded(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetNotFoundError, match='Dataset not found'):
            SEN2VENUS(root=tmp_path, regions=['FGMANAUS'])

    def test_corrupted(self, tmp_path: Path) -> None:
        archive = tmp_path / 'FGMANAUS.zip'
        archive.write_bytes(b'bad')
        with pytest.raises(RuntimeError, match='Archive'):
            SEN2VENUS(root=tmp_path, regions=['FGMANAUS'], checksum=True)

    def test_checksum_disabled(self, tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
        # use a valid archive with an incorrect expected checksum
        shutil.copy(DATA / 'FGMANAUS.zip', tmp_path)
        monkeypatch.setitem(SEN2VENUS.md5s, 'FGMANAUS', '0' * 32)
        dataset = SEN2VENUS(root=tmp_path, regions=['FGMANAUS'], checksum=False)
        assert len(dataset) == 4

    def test_plot(self, dataset: SEN2VENUS) -> None:
        figure = dataset.plot(dataset[0], suptitle='Test')
        plt.close(figure)

    def test_plot_without_titles(self, dataset: SEN2VENUS) -> None:
        figure = dataset.plot(dataset[0], show_titles=False)
        assert all(ax.get_title() == '' for ax in figure.axes)
        plt.close(figure)

    def test_pred_plot(self, dataset: SEN2VENUS) -> None:
        sample = dataset[0]
        sample['prediction'] = sample['image_hr']
        figure = dataset.plot(sample, suptitle='Test')

        assert len(figure.axes) == 3 + int(dataset.swir)

        plt.close(figure)
