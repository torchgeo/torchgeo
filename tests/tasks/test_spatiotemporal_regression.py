# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os
from pathlib import Path
from typing import Literal

import pytest
import torch
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.loggers import TensorBoardLogger

from torchgeo.callbacks import TensorBoardCallback
from torchgeo.datamodules import MisconfigurationException, QuakeSetDataModule
from torchgeo.main import main
from torchgeo.tasks import SpatioTemporalRegression


class TestSpatioTemporalRegressionTask:
    @pytest.mark.parametrize('name', ['quakeset_regression'])
    def test_trainer(self, name: str, fast_dev_run: bool) -> None:
        if 'quakeset' in name:
            pytest.importorskip('h5py', minversion='3.10')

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

    def test_predict_step(self) -> None:
        st_task = SpatioTemporalRegression(in_channels=4)
        # (B=2, T=3, C=4, H=16, W=16)
        batch = {'image': torch.randn(2, 3, 4, 16, 16)}
        prediction = st_task.predict_step(batch, 0)
        assert prediction.shape == (2, 1)

    def test_forward_shape(self) -> None:
        task = SpatioTemporalRegression(in_channels=10, num_outputs=20)
        x = torch.randn(2, 9, 10, 32, 32)
        y_hat = task(x)
        assert y_hat.shape == (2, 20)

    @pytest.mark.parametrize('loss', ['mse', 'mae'])
    def test_losses(self, loss: Literal['mse', 'mae']) -> None:
        task = SpatioTemporalRegression(in_channels=3, loss=loss)
        batch = {
            'image': torch.randn(2, 4, 3, 16, 16),
            'label': torch.randn(2),
            'length': torch.tensor([4, 4]),
        }
        try:
            task.training_step(batch, 0)
        except MisconfigurationException:
            pass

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

        datamodule = QuakeSetDataModule(
            root='tests/data/quakeset', batch_size=1, task='regression'
        )
        model = SpatioTemporalRegression(in_channels=2)
        trainer = Trainer(
            accelerator='cpu',
            callbacks=callback(),
            fast_dev_run=fast_dev_run,
            logger=logger(tmp_path),
            max_epochs=1,
        )
        trainer.validate(model=model, datamodule=datamodule)
