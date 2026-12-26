# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os
from pathlib import Path

import pytest
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.loggers import TensorBoardLogger

from torchgeo.callbacks import TensorBoardCallback
from torchgeo.datamodules import (
    CopernicusBenchBiomassS3DataModule,
    MisconfigurationException,
)
from torchgeo.main import main
from torchgeo.tasks import SpatioTemporalPixelwiseRegression


class TestSpatioTemporalPixelwiseRegression:
    @pytest.mark.parametrize('name', ['copernicus_biomass_s3_ts'])
    def test_trainer(self, name: str, fast_dev_run: bool) -> None:
        config = os.path.join('tests', 'conf', name + '.yaml')

        args = [
            '--config',
            config,
            '--trainer.accelerator',
            'cpu',
            '--trainer.fast_dev_run',
            str(fast_dev_run),
            '--trainer.max_epochs',
            '1',
            '--trainer.log_every_n_steps',
            '1',
        ]

        main(['fit', *args])
        try:
            main(['test', *args])
        except MisconfigurationException:
            pass
        try:
            main(['predict', *args])
        except MisconfigurationException:
            pass

    def test_predict(self) -> None:
        root = os.path.join('tests', 'data', 'copernicus', 'l3_biomass_s3')
        model = SpatioTemporalPixelwiseRegression(
            in_channels=3, hidden_dim=8, num_layers=1
        )
        datamodule = CopernicusBenchBiomassS3DataModule(
            root=root,
            batch_size=1,
            mode='time-series',
            bands=('Oa08_radiance', 'Oa06_radiance', 'Oa04_radiance'),
        )
        datamodule.setup('test')
        datamodule.predict_dataset = datamodule.test_dataset
        trainer = Trainer(accelerator='cpu')
        predictions = trainer.predict(model=model, datamodule=datamodule)

        assert predictions is not None
        assert predictions[0].shape == (1, 1, 282, 282)  # ty: ignore[missing-union-attribute]

    @pytest.mark.parametrize(
        'callback,logger', [(TensorBoardCallback, TensorBoardLogger)]
    )
    def test_plotting(
        self,
        callback: type[Callback],
        logger: type[TensorBoardLogger],
        fast_dev_run: bool,
        tmp_path: Path,
    ) -> None:
        # https://github.com/Lightning-AI/pytorch-lightning/blob/2.4.0/requirements/pytorch/loggers.info
        if logger == TensorBoardLogger:
            pytest.importorskip('tensorboard', minversion='2.9.1')

        datamodule = CopernicusBenchBiomassS3DataModule(
            root='tests/data/copernicus/l3_biomass_s3',
            batch_size=1,
            mode='time-series',
            bands=('Oa08_radiance', 'Oa06_radiance', 'Oa04_radiance'),
        )
        model = SpatioTemporalPixelwiseRegression(hidden_dim=8, num_layers=1)
        trainer = Trainer(
            accelerator='cpu',
            callbacks=callback(),
            fast_dev_run=fast_dev_run,
            logger=logger(tmp_path),
            max_epochs=1,
        )
        trainer.validate(model=model, datamodule=datamodule)
>>>>>>> 3161b057f (Spatiotemporal pixelwise regression tests)
