# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os
import shutil
from pathlib import Path
from typing import Literal, cast

import matplotlib.pyplot as plt
import pytest
import torch
from _pytest.fixtures import SubRequest
from pytest import MonkeyPatch
from torch import nn
from torch.utils.data import ConcatDataset

from torchgeo.datasets import PLANTEUR, DatasetNotFoundError


class TestPLANTEUR:
    @pytest.fixture(
        params=[
            {'folds': (1, 4), 'bands': PLANTEUR.s2_bands, 'mode': 'semantic'},
            {'folds': (1, 4), 'bands': ('B04', 'B03', 'B02'), 'mode': 'semantic'},
            {'folds': (1, 4), 'bands': PLANTEUR.ls_bands, 'mode': 'semantic'},
            {'folds': (1, 4), 'bands': PLANTEUR.ls_pan_bands, 'mode': 'semantic'},
            {'folds': (1, 4), 'bands': PLANTEUR.s1_bands, 'mode': 'semantic'},
            {'folds': (1, 4), 'bands': PLANTEUR.s2_bands, 'mode': 'instance'},
        ]
    )
    def dataset(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, request: SubRequest
    ) -> PLANTEUR:
        params: dict[str, str | tuple[str, ...] | tuple[int, ...]] = request.param

        root = os.path.join('tests', 'data', 'planteur')
        bands = params['bands']
        mode = cast(Literal['semantic', 'instance'], params['mode'])
        transforms = nn.Identity()

        # restrict asset list to test data only
        monkeypatch.setattr(
            PLANTEUR,
            'assets_paths',
            {k: v[:5] for k, v in PLANTEUR.assets_paths.items()},
        )

        planteur = PLANTEUR(
            root=root,
            folds=params['folds'],  # ty: ignore[invalid-argument-type]
            bands=bands,  # ty: ignore[invalid-argument-type]
            mode=mode,
            transforms=transforms,
        )
        return planteur

    def test_getitem_semantic(self, dataset: PLANTEUR) -> None:
        x = dataset[0]
        assert isinstance(x, dict)
        assert isinstance(x['image'], torch.Tensor)
        assert isinstance(x['mask'], torch.Tensor)

    def test_getitem_instance(self, dataset: PLANTEUR) -> None:
        dataset.mode = 'instance'
        x = dataset[0]
        assert isinstance(x, dict)
        assert isinstance(x['image'], torch.Tensor)
        assert isinstance(x['mask'], torch.Tensor)
        assert isinstance(x['bbox_xyxy'], torch.Tensor)
        assert isinstance(x['label'], torch.Tensor)

    def test_len(self, dataset: PLANTEUR) -> None:
        assert len(dataset) == 4

    def test_add(self, dataset: PLANTEUR) -> None:
        ds = dataset + dataset
        assert isinstance(ds, ConcatDataset)
        assert len(ds) == 8

    def test_not_downloaded(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetNotFoundError, match='Dataset not found'):
            PLANTEUR(tmp_path)

    def test_download(self, tmp_path: Path) -> None:
        url = os.path.join('tests', 'data', 'planteur', 'PLANTEUR')
        monkeypatch = MonkeyPatch()
        monkeypatch.setattr(PLANTEUR, 'url_base', url)
        monkeypatch.setattr(
            PLANTEUR,
            'assets_paths',
            {k: v[:5] for k, v in PLANTEUR.assets_paths.items()},
        )
        root = tmp_path
        PLANTEUR(root, download=True)

    def test_already_downloaded(self, tmp_path: Path) -> None:
        root = os.path.join('tests', 'data', 'planteur')
        monkeypatch = MonkeyPatch()
        monkeypatch.setattr(
            PLANTEUR,
            'assets_paths',
            {k: v[:5] for k, v in PLANTEUR.assets_paths.items()},
        )
        PLANTEUR(root)

    def test_missing_file(self, tmp_path: Path) -> None:
        shutil.copytree(
            os.path.join('tests', 'data', 'planteur'),
            os.path.join(tmp_path, 'planteur'),
        )
        os.unlink(
            os.path.join(
                tmp_path, 'planteur', 'PLANTEUR', 'ANNOTATIONS', 'TARGET_0.npy'
            )
        )
        with pytest.raises(DatasetNotFoundError):
            PLANTEUR(os.path.join(tmp_path, 'planteur'))

    def test_missing_directory(self, tmp_path: Path) -> None:
        shutil.copytree(
            os.path.join('tests', 'data', 'planteur'),
            os.path.join(tmp_path, 'planteur'),
        )
        shutil.rmtree(os.path.join(tmp_path, 'planteur', 'PLANTEUR', 'ANNOTATIONS'))
        with pytest.raises(DatasetNotFoundError):
            PLANTEUR(os.path.join(tmp_path, 'planteur'))

    def test_invalid_fold(self) -> None:
        with pytest.raises(AssertionError):
            PLANTEUR(folds=(0,))

    def test_invalid_bands(self) -> None:
        with pytest.raises(ValueError, match='bands must be a subset of'):
            PLANTEUR(bands=('B01',))

    def test_invalid_bands_empty(self) -> None:
        with pytest.raises(ValueError, match='bands must not be empty'):
            PLANTEUR(bands=())

    def test_norm(self, dataset: PLANTEUR) -> None:
        x = dataset[0]
        unnormed_dataset = PLANTEUR(root=dataset.root, norm=False)
        x2 = unnormed_dataset[0]
        assert not torch.equal(x['image'], x2['image']), (
            'tensor shall change when normalized'
        )

    def test_plot(self, dataset: PLANTEUR) -> None:
        if dataset.bands in (PLANTEUR.s1_bands, PLANTEUR.ls_pan_bands):
            return  # not enough bands to plot
        x = dataset[0].copy()
        dataset.plot(x, suptitle='Test')
        plt.close()
        dataset.plot(x, show_titles=False)
        plt.close()
        x['prediction'] = x['mask'].clone()
        if dataset.mode == 'instance':
            x['prediction_labels'] = x['label'].clone()
        dataset.plot(x)
        plt.close()
