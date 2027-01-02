# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os

import pytest
import torch
from lightning.pytorch import Trainer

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

    def test_r2_metrics(self) -> None:
        labels = ['a', 'b', 'c']
        model = TemporalRegression(
            in_channels=5, num_outputs=3, labels=labels, len_max_seq=3
        )
        y = torch.randn(16, 3)
        y_hat = y + 0.1 * torch.randn(16, 3)
        model.test_metrics.update(y_hat, y)
        metrics = model.test_metrics.compute()

        per_channel = torch.stack([metrics[f'test_R2_{label}'] for label in labels])
        assert torch.allclose(metrics['test_R2'], per_channel.mean())
        assert torch.all(per_channel > 0.5)
