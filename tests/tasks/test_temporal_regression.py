# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os
from pathlib import Path

import pytest
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.loggers import TensorBoardLogger

from torchgeo.callbacks import TensorBoardCallback
from torchgeo.datamodules import AirQualityDataModule, MisconfigurationException
from torchgeo.datasets import AirQuality
from torchgeo.main import main
from torchgeo.tasks import TemporalRegression


class TestTemporalRegression:
    @pytest.mark.parametrize('name', ['air_quality_mse', 'air_quality_mae'])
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
        root = os.path.join('tests', 'data', 'air_quality')
        model = TemporalRegression(in_channels=17, num_outputs=17, len_max_seq=3)
        datamodule = AirQualityDataModule(root=root)
        datamodule.predict_dataset = AirQuality(root)
        trainer = Trainer(accelerator='cpu')
        trainer.predict(model=model, datamodule=datamodule)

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

        datamodule = AirQualityDataModule(
            root='tests/data/air_quality',
            batch_size=1,
            val_split_pct=0.3,
            input_steps=3,
            target_steps=2,
        )
        model = TemporalRegression(
            in_channels=17, num_outputs=17, out_steps=2, len_max_seq=3
        )
        trainer = Trainer(
            accelerator='cpu',
            callbacks=callback(),
            fast_dev_run=fast_dev_run,
            logger=logger(tmp_path),
            max_epochs=1,
        )
        trainer.validate(model=model, datamodule=datamodule)
