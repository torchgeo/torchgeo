# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os
from pathlib import Path

import pytest
import torch
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.loggers import TensorBoardLogger

from torchgeo.callbacks import TensorBoardCallback
from torchgeo.datamodules import MisconfigurationException, VHR10DataModule
from torchgeo.datasets import VHR10
from torchgeo.main import main
from torchgeo.tasks import InstanceSegmentation

# mAP metric requires pycocotools to be installed
pytest.importorskip('pycocotools')


class PredictInstanceSegmentationDataModule(VHR10DataModule):
    def setup(self, stage: str) -> None:
        self.predict_dataset = VHR10(**self.kwargs)


class TestInstanceSegmentation:
    @pytest.mark.parametrize('name', ['vhr10_ins_seg'])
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

    def test_invalid_model(self) -> None:
        match = 'Invalid model type'
        with pytest.raises(ValueError, match=match):
            InstanceSegmentation(model='invalid_model')

    def test_invalid_backbone(self) -> None:
        match = 'Invalid backbone type'
        with pytest.raises(ValueError, match=match):
            InstanceSegmentation(backbone='invalid_backbone')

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

        datamodule = VHR10DataModule(
            root='tests/data/vhr10', batch_size=1, checksum=False
        )
        model = InstanceSegmentation(num_classes=11)
        trainer = Trainer(
            accelerator='cpu',
            callbacks=callback(),
            fast_dev_run=fast_dev_run,
            logger=logger(tmp_path),
            max_epochs=1,
        )
        trainer.validate(model=model, datamodule=datamodule)

    def test_predict(self, fast_dev_run: bool) -> None:
        datamodule = PredictInstanceSegmentationDataModule(
            root='tests/data/vhr10', batch_size=1, num_workers=0, checksum=False
        )
        model = InstanceSegmentation(num_classes=11)
        trainer = Trainer(
            accelerator='cpu',
            fast_dev_run=fast_dev_run,
            log_every_n_steps=1,
            max_epochs=1,
        )
        trainer.predict(model=model, datamodule=datamodule)

    def test_freeze_backbone(self) -> None:
        task = InstanceSegmentation(freeze_backbone=True)
        for param in task.model.backbone.parameters():
            assert param.requires_grad is False

        for head in ['rpn', 'roi_heads']:
            for param in getattr(task.model, head).parameters():
                assert param.requires_grad is True

    @pytest.mark.parametrize('in_channels', [1, 4])
    def test_multispectral_support(self, in_channels: int) -> None:
        model = InstanceSegmentation(in_channels=in_channels, num_classes=2)
        model.eval()
        sample = [torch.randn(in_channels, 32, 32)]
        with torch.inference_mode():
            model(sample)
