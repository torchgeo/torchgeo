# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import pytest
import rasterio
import shapely
import shapely.wkt
import torch
from _pytest.fixtures import SubRequest
from geopandas import GeoSeries
from geopandas.testing import assert_geoseries_equal
from rasterio.transform import from_origin
from torch import nn

from torchgeo.datasets import (
    DatasetNotFoundError,
    IntersectionDataset,
    RGBBandsMissingError,
    Sentinel1,
    Sentinel2,
    UnionDataset,
)


class TestSentinel1:
    @pytest.fixture(
        params=[
            # Only horizontal or vertical receive
            ['HH'],
            ['HV'],
            ['VV'],
            ['VH'],
            # Both horizontal and vertical receive
            ['HH', 'HV'],
            ['HV', 'HH'],
            ['VV', 'VH'],
            ['VH', 'VV'],
        ]
    )
    def dataset(self, request: SubRequest) -> Sentinel1:
        root = os.path.join('tests', 'data', 'sentinel1')
        bands = request.param
        transforms = nn.Identity()
        return Sentinel1(root, bands=bands, transforms=transforms)

    def test_getitem(self, dataset: Sentinel1) -> None:
        x = dataset[dataset.bounds]
        assert isinstance(x, dict)
        assert isinstance(x['image'], torch.Tensor)

    def test_len(self, dataset: Sentinel1) -> None:
        assert len(dataset) == 1

    def test_and(self, dataset: Sentinel1) -> None:
        ds = dataset & dataset
        assert isinstance(ds, IntersectionDataset)

    def test_or(self, dataset: Sentinel1) -> None:
        ds = dataset | dataset
        assert isinstance(ds, UnionDataset)

    def test_plot(self, dataset: Sentinel2) -> None:
        x = dataset[dataset.bounds]
        dataset.plot(x, suptitle='Test')
        plt.close()

    def test_no_data(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetNotFoundError, match='Dataset not found'):
            Sentinel1(tmp_path)

    def test_empty_bands(self) -> None:
        with pytest.raises(AssertionError, match="'bands' cannot be an empty list"):
            Sentinel1(bands=[])

    @pytest.mark.parametrize('bands', [['HH', 'HH'], ['HH', 'HV', 'HH']])
    def test_duplicate_bands(self, bands: list[str]) -> None:
        with pytest.raises(AssertionError, match="'bands' contains duplicate bands"):
            Sentinel1(bands=bands)

    @pytest.mark.parametrize('bands', [['HH_HV'], ['HH', 'HV', 'HH_HV']])
    def test_invalid_bands(self, bands: list[str]) -> None:
        with pytest.raises(AssertionError, match="invalid band 'HH_HV'"):
            Sentinel1(bands=bands)

    @pytest.mark.parametrize(
        'bands', [['HH', 'VV'], ['HH', 'VH'], ['VV', 'HV'], ['HH', 'HV', 'VV', 'VH']]
    )
    def test_dual_transmit(self, bands: list[str]) -> None:
        with pytest.raises(AssertionError, match="'bands' cannot contain both "):
            Sentinel1(bands=bands)

    def test_invalid_index(self, dataset: Sentinel1) -> None:
        with pytest.raises(
            IndexError, match=r'index: .* not found in dataset with bounds:'
        ):
            dataset[-1:-1, -1:-1, pd.Timestamp.min : pd.Timestamp.min]


class TestSentinel2:
    @pytest.fixture
    def dataset(self) -> Sentinel2:
        root = os.path.join('tests', 'data', 'sentinel2')
        res = (10.0, 10.0)
        transforms = nn.Identity()
        bands = [
            'B01',
            'B02',
            'B03',
            'B04',
            'B05',
            'B06',
            'B07',
            'B08',
            'B8A',
            'B09',
            'B11',
            'B12',
        ]
        return Sentinel2(root, res=res, transforms=transforms, bands=bands)

    def test_getitem(self, dataset: Sentinel2) -> None:
        x = dataset[dataset.bounds]
        assert isinstance(x, dict)
        assert isinstance(x['image'], torch.Tensor)

    def test_len(self, dataset: Sentinel2) -> None:
        assert len(dataset) == 4

    def test_and(self, dataset: Sentinel2) -> None:
        ds = dataset & dataset
        assert isinstance(ds, IntersectionDataset)

    def test_or(self, dataset: Sentinel2) -> None:
        ds = dataset | dataset
        assert isinstance(ds, UnionDataset)

    def test_no_data(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetNotFoundError, match='Dataset not found'):
            Sentinel2(tmp_path)

    def test_plot(self, dataset: Sentinel2) -> None:
        x = dataset[dataset.bounds]
        dataset.plot(x, suptitle='Test')
        plt.close()

    def test_plot_wrong_bands(self, dataset: Sentinel2) -> None:
        bands = ['B02']
        ds = Sentinel2(dataset.paths, res=dataset.res, bands=bands)
        x = dataset[dataset.bounds]
        with pytest.raises(
            RGBBandsMissingError, match='Dataset does not contain some of the RGB bands'
        ):
            ds.plot(x)

    def test_invalid_index(self, dataset: Sentinel2) -> None:
        with pytest.raises(
            IndexError, match=r'index: .* not found in dataset with bounds:'
        ):
            dataset[0:0, 0:0, pd.Timestamp.min : pd.Timestamp.min]

    def test_float_res(self, dataset: Sentinel2) -> None:
        Sentinel2(dataset.paths, res=10.0, bands=dataset.bands)

    @pytest.mark.parametrize('crs', [None, pyproj.CRS('EPSG:3857')])
    def test_true_footprint_from_metadata(self, crs: pyproj.CRS | None) -> None:
        root = os.path.join('tests', 'data', 'sentinel2')
        ds = Sentinel2(root, res=(10.0, 10.0), crs=crs, bands=['B02'])

        def read_footprint_wkt(filepath: str) -> str:
            metadata_path = filepath.split('GRANULE')[0] + 'MTD_MSIL1C.xml'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with rasterio.open(metadata_path) as src:
                    return src.tags()['FOOTPRINT']

        expected = GeoSeries(
            ds.index['filepath'].map(read_footprint_wkt).map(shapely.wkt.loads),
            crs='EPSG:4326',
        ).to_crs(ds.crs)
        assert_geoseries_equal(ds.index.geometry, expected)

    def test_footprint_none_without_metadata(
        self, dataset: Sentinel2, tmp_path: Path
    ) -> None:
        filepath = next(iter(dataset.files))
        # Move this raster to a directory where it does not find metadata file
        link = tmp_path / Path(filepath).name
        link.symlink_to(Path(filepath).resolve())

        with rasterio.open(link) as src:
            assert dataset.footprint_from_datasource(src) is None

    @pytest.mark.parametrize(
        'level,tag', [('L1C', 'RADIO_ADD_OFFSET'), ('L2A', 'BOA_ADD_OFFSET')]
    )
    def test_harmonize(self, tmp_path: Path, level: str, tag: str) -> None:
        _write_product(tmp_path, level, 'T16TFM_20220412T162841', [0, 1500], tag)
        ds = Sentinel2(tmp_path, bands=['B02'])
        assert ds[ds.bounds]['image'].unique().tolist() == [0, 500]
        ds = Sentinel2(tmp_path, bands=['B02'], harmonize=False)
        assert ds[ds.bounds]['image'].unique().tolist() == [0, 1500]

    @pytest.mark.parametrize('time_series', [False, True])
    def test_harmonize_mixed_baselines(self, tmp_path: Path, time_series: bool) -> None:
        # Older product without offset, newer product with offset
        _write_product(tmp_path / 'a', 'L1C', 'T16TFM_20210412T162841', [0, 700])
        _write_product(
            tmp_path / 'b',
            'L1C',
            'T16TFM_20220412T162841',
            [1800, 1800],
            'RADIO_ADD_OFFSET',
        )
        ds = Sentinel2(tmp_path, bands=['B02'], time_series=time_series)
        image = ds[500000:500020, 4499980:4500000]['image']
        if time_series:
            assert image[0].unique().tolist() == [0, 700]
            assert image[1].unique().tolist() == [800]
        else:
            # Nodata in one product is filled by the other
            assert image.unique().tolist() == [700, 800]

    @pytest.mark.parametrize('layout', ['flat', 'no_metadata'])
    def test_harmonize_without_metadata(self, tmp_path: Path, layout: str) -> None:
        prefix = 'T16TFM_20220412T162841'
        _write_product(tmp_path, 'L1C', prefix, [0, 1500], 'RADIO_ADD_OFFSET')
        product = tmp_path / f'{prefix}.SAFE'
        (product / 'MTD_MSIL1C.xml').unlink()
        if layout == 'flat':
            (product / 'GRANULE' / 'granule' / 'IMG_DATA' / f'{prefix}_B02.tif').rename(
                tmp_path / f'{prefix}_B02.tif'
            )
        ds = Sentinel2(tmp_path, bands=['B02'])
        assert ds[ds.bounds]['image'].unique().tolist() == [0, 1500]


def _write_product(
    root: Path, level: str, prefix: str, values: list[int], tag: str | None = None
) -> None:
    """Write a minimal .SAFE product with a single band split into two columns."""
    product = root / f'{prefix}.SAFE'
    img_data = product / 'GRANULE' / 'granule' / 'IMG_DATA'
    img_data.mkdir(parents=True)
    offsets = f'<{tag} band_id="1">-1000</{tag}>' if tag else ''
    # The GDAL driver identifies product metadata by its schema location
    footprint = '40.7 -87.1 40.6 -87.1 40.6 -86.9 40.7 -86.9 40.7 -87.1'
    (product / f'MTD_MSI{level}.xml').write_text(
        f'<n1:Level-{level[1:]}_User_Product xmlns:n1="https://example.com" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        f'xsi:schemaLocation="User_Product_Level-{level[1:]}.xsd">'
        '<n1:General_Info><Product_Info><Query_Options completeSingleTile="true">'
        '<PRODUCT_FORMAT>SAFE_COMPACT</PRODUCT_FORMAT></Query_Options>'
        '<Product_Organisation></Product_Organisation>'
        f'</Product_Info>{offsets}</n1:General_Info>'
        '<n1:Geometric_Info><Product_Footprint><Product_Footprint>'
        f'<Global_Footprint><EXT_POS_LIST>{footprint}</EXT_POS_LIST></Global_Footprint>'
        '</Product_Footprint></Product_Footprint></n1:Geometric_Info>'
        f'</n1:Level-{level[1:]}_User_Product>'
    )
    data = np.tile(np.array(values, dtype=np.uint16), (2, 1))
    with rasterio.open(
        img_data / f'{prefix}_B02.tif',
        'w',
        driver='GTiff',
        height=2,
        width=2,
        count=1,
        dtype='uint16',
        crs='EPSG:32616',
        transform=from_origin(500000, 4500000, 10, 10),
    ) as f:
        f.write(data, 1)
