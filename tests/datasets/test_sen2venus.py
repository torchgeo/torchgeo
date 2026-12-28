# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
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
            'FGMANAUS': '204544832bc865c4ddf211d244bc5941',
            'FR-LQ1': '3df66ab9171c0da3d30f99908871c010',
        }
        monkeypatch.setattr(SEN2VENUS, 'url', str(DATA / '{}.zip'))
        monkeypatch.setattr(SEN2VENUS, 'md5s', md5s)

    # SWIR should still be 20 m with 10m inputs
    @pytest.fixture(params=[(10, True), (20, False)])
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

    def test_bands(self, dataset: SEN2VENUS) -> None:
        # select two bands but in reverse order
        bands = [dataset.bands[3], dataset.bands[0]]
        selected = SEN2VENUS(
            root=dataset.root,
            resolution=dataset.resolution,
            regions=REGIONS,
            bands=bands,
            swir=dataset.swir,
        )
        expected = dataset[0]
        indices = [3, 0]
        for key in ('image_lr', 'image_hr'):
            expected[key] = expected[key][indices]

        # SWIR uses its own fixed bands, B11 and B12.
        torch.testing.assert_close(selected[0], expected, rtol=0, atol=0)

    def test_len(self, dataset: SEN2VENUS) -> None:
        assert len(dataset) == 8

    def test_already_downloaded(self, dataset: SEN2VENUS) -> None:
        SEN2VENUS(root=dataset.root, regions=REGIONS)

    def test_not_yet_extracted(self, tmp_path: Path) -> None:
        shutil.copy(DATA / 'FGMANAUS.zip', tmp_path)
        SEN2VENUS(root=tmp_path, regions=['FGMANAUS'])

    def test_not_downloaded(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetNotFoundError, match='Dataset not found'):
            SEN2VENUS(root=tmp_path, regions=['FGMANAUS'])

    def test_corrupted(self, tmp_path: Path) -> None:
        archive = tmp_path / 'FGMANAUS.zip'
        archive.write_bytes(b'bad')
        with pytest.raises(RuntimeError, match='Archive'):
            SEN2VENUS(root=tmp_path, regions=['FGMANAUS'], checksum=True)

    def test_plot(self, dataset: SEN2VENUS) -> None:
        dataset.plot(dataset[0], suptitle='Test')
        plt.close()

        # use 2 bands to test grayscale plotting
        bands = dataset.bands[:2]
        selected = SEN2VENUS(dataset.root, dataset.resolution, REGIONS, bands)
        selected.plot(selected[0], show_titles=False)
        plt.close()

    def test_pred_plot(self, dataset: SEN2VENUS) -> None:
        sample = dataset[0]
        sample['prediction'] = sample['image_hr']
        dataset.plot(sample, suptitle='Test')
        plt.close()
