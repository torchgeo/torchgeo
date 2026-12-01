#!/usr/bin/env python3

# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os

import fiona
import numpy as np

LANDSAT_SIZE = 64
NUM_SAMPLES = 5
MAX_NUM_TIME_STEPS = 10
np.random.seed(0)

FILENAME_HIERARCHY = dict[str, 'FILENAME_HIERARCHY'] | list[str]

filenames: FILENAME_HIERARCHY = {
    'DATA_S2': ['S2'],
    'DATA_S1': ['S1'],
    'DATA_LS': ['LS'],
    'DATA_LS_PAN': ['LSPAN'],
    'ANNOTATIONS': ['TARGET'],
    'INSTANCE_ANNOTATIONS': ['INSTANCES'],
}


def create_file(path: str) -> None:
    for i in range(NUM_SAMPLES):
        new_path = f'{path}_{i}.npy'
        fn = os.path.basename(new_path)
        t = np.random.randint(1, MAX_NUM_TIME_STEPS)
        if fn.startswith('S2'):
            data = np.random.randint(0, 2**16, size=(t, 10, 128, 128)).astype(np.uint16)
        elif fn.startswith('S1'):
            data = np.random.lognormal(0, 2, size=(t, 2, 128, 128)).astype(np.float32)
        elif fn.startswith('LS'):
            data = np.random.randint(0, 2**16, size=(t, 10, 64, 64)).astype(np.uint16)
        elif fn.startswith('LS_PAN'):
            data = np.random.randint(0, 2**16, size=(t, 3, 128, 128)).astype(np.uint16)
        elif fn.startswith('TARGET'):
            data = np.random.randint(0, 9, size=(1, 128, 128)).astype(np.uint8)
        elif fn.startswith('INSTANCES'):
            data = np.random.randint(0, 2750, size=(128, 128)).astype(np.int32)
        np.save(new_path, data)


def create_directory(directory: str, hierarchy: FILENAME_HIERARCHY) -> None:
    if isinstance(hierarchy, dict):
        # Recursive case
        for key, value in hierarchy.items():
            path = os.path.join(directory, key)
            os.makedirs(path, exist_ok=True)
            create_directory(path, value)
    else:
        # Base case
        for value in hierarchy:
            path = os.path.join(directory, value)
            create_file(path)


if __name__ == '__main__':
    create_directory('PLANTEUR', filenames)

    schema = {'geometry': 'Polygon', 'properties': {'Fold': 'int', 'ID_PATCH': 'int'}}
    with fiona.open(
        os.path.join('PLANTEUR', 'metadata.geojson'),
        'w',
        'GeoJSON',
        crs='EPSG:4326',
        schema=schema,
    ) as f:
        folds = [1, 4, 5]
        for i in range(NUM_SAMPLES):
            f.write(
                {
                    'geometry': {
                        'type': 'Polygon',
                        'coordinates': [[[0, 0], [0, 1], [1, 1], [1, 0], [0, 0]]],
                    },
                    'id': str(i),
                    'properties': {'Fold': folds[i % 3], 'ID_PATCH': i},
                }
            )
