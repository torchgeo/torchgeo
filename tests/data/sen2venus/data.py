#!/usr/bin/env python3

# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Generate synthetic SEN2VENUS test data."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import rasterio

REGIONS = ('FGMANAUS', 'FR-LQ1')
DATES = ('2019-07-27', '2019-12-04')
PATCHES = (0, 7)
TILE = '21MTT'
CATEGORIES = (
    ('b2b3b4b8', 10, 4),
    ('b2b3b4b8', 5, 4),
    ('b5b6b7b8a', 20, 4),
    ('b5b6b7b8a', 5, 4),
    ('b11b12', 20, 2),
)


def write_tiff(path: Path, resolution: int, count: int) -> None:
    """Write a random int16 GeoTIFF."""
    size = 80 // resolution  # each image covers the same 80 m square
    data = np.random.randint(-1000, 12000, (count, size, size), dtype=np.int16)
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=size,
        width=size,
        count=count,
        dtype=np.int16,
        crs='EPSG:32721',
        # fixed upper-left UTM coordinates, reused for both test regions
        transform=rasterio.transform.from_origin(
            199980, 9725405, resolution, resolution
        ),
        compress='deflate',
    ) as dst:
        dst.write(data)


def create_dummy_sen2venus(root: Path) -> None:
    """Create images and a tab-separated index for each region."""
    for region in REGIONS:
        region_dir = root / region
        rows = []

        # each row pairs images from the same date and patch
        for date in DATES:
            for patch in PATCHES:
                row = {}
                for group, resolution, count in CATEGORIES:
                    column = f'{group}_{resolution:02d}m'
                    archive = f'{region}_{date}_{TILE}_{column}'
                    name = f'{region}_{patch}_{date}_{TILE}_{column}.tif'
                    member = f'{group}/{resolution:02d}m/{name}'

                    path = region_dir / 'images' / archive / member
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_tiff(path, resolution, count)
                    row[column] = f'{archive}.zip/{member}'
                rows.append(row)

        # keep the row index as the unnamed first column in index.csv
        pd.DataFrame(rows).to_csv(
            region_dir / 'index.csv', sep='\t', lineterminator='\n'
        )


def create_archives(root: Path) -> None:
    """Package the images and index, then print the region checksums."""
    for region in REGIONS:
        region_dir = root / region
        archive_path = root / f'{region}.zip'
        with ZipFile(archive_path, 'w', ZIP_DEFLATED) as outer:
            outer.write(region_dir / 'index.csv', f'{region}/index.csv')

            # each date and band group has its own zip
            for folder in sorted((region_dir / 'images').iterdir(), reverse=True):
                inner_path = region_dir / f'{folder.name}.zip'
                with ZipFile(inner_path, 'w', ZIP_DEFLATED) as inner:
                    # keep the zip order different from the index order
                    for path in sorted(folder.rglob('*.tif'), reverse=True):
                        inner.write(path, path.relative_to(folder))
                outer.write(inner_path, inner_path.relative_to(root))

        checksum = hashlib.md5(archive_path.read_bytes()).hexdigest()
        print(f"'{region}': '{checksum}',")


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    create_dummy_sen2venus(root)
    create_archives(root)
