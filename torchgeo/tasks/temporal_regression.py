# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Tasks for temporal regression."""

from typing import Any, Literal

import einops
from torch import Tensor, nn
from torchmetrics import R2Score
from torchmetrics.wrappers import ClasswiseWrapper

from ..datasets.utils import Sample
from ..models import LTAE
from .base import BaseTask
from .mixins import RegressionMixin


class TemporalRegression(RegressionMixin, BaseTask):
    """Task for sequence-to-sequence temporal regression.

    .. versionadded:: 0.10

    .. versionchanged:: 0.11
       Added :class:`~torchmetrics.R2Score` metrics.
    """

    def __init__(
        self,
        model: Literal['ltae'] = 'ltae',
        in_channels: int = 1,
        num_outputs: int = 1,
        labels: list[str] | None = None,
        out_steps: int = 1,
        loss: Literal['mae', 'mse'] = 'mse',
        lr: float = 1e-3,
        patience: int = 10,
        **kwargs: Any,
    ) -> None:
        """Initialize a new TemporalRegression instance.

        Args:
            model: Name of the model architecture.
            in_channels: Number of input features per time step
                (the *C* dimension of the *(B, T, C)* input tensor).
            num_outputs: Number of output features per time step
                (the *C* dimension of the *(B, T, C)* target tensor).
            labels: List of feature names.
            out_steps: Number of output time steps
                (the *T* dimension of the *(B, T, C)* target tensor).
            loss: Loss function.
            lr: Learning rate for optimizer.
            patience: Patience for learning rate scheduler.
            **kwargs: Additional keyword arguments passed to the model constructor.
        """
        self.kwargs = kwargs
        super().__init__()

    def configure_models(self) -> None:
        """Initialize the model."""
        match self.hparams['model']:
            case 'ltae':
                out = self.hparams['num_outputs'] * self.hparams['out_steps']
                ltae = LTAE(in_channels=self.hparams['in_channels'], **self.kwargs)
                linear = nn.Linear(ltae.n_neurons[-1], out)
                self.model = nn.Sequential(ltae, linear)

    def configure_metrics(self) -> None:
        r"""Initialize the performance metrics.

        In addition to the metrics of :class:`~torchgeo.tasks.mixins.RegressionMixin`
        (``MSE``, ``RMSE``, ``MAE``), includes:

        * :class:`~torchmetrics.R2Score` (``R2``): coefficient of determination,
          :math:`1 - \frac{SS_{res}}{SS_{tot}}`, averaged uniformly over all
          outputs. If there are multiple outputs, per-output values are reported
          as well (``R2_<label>``).
        """
        super().configure_metrics()

        num_outputs = self.hparams['num_outputs']
        labels = self.hparams['labels']

        for metrics in [self.train_metrics, self.val_metrics, self.test_metrics]:
            if num_outputs > 1:
                metrics.add_metrics(
                    {
                        'R2': R2Score(multioutput='uniform_average'),
                        'R2Classwise': ClasswiseWrapper(
                            R2Score(multioutput='raw_values'),
                            labels=labels,
                            prefix='R2_',
                        ),
                    }
                )
            else:
                metrics.add_metrics({'R2': R2Score()})

    def _shared_step(self, batch: Sample, batch_idx: int, stage: str) -> Tensor:
        """Forward pass, loss computation, and metric update for all splits.

        Args:
            batch: The output of the DataLoader.
            batch_idx: Integer displaying index of this batch.
            stage: One of 'train', 'val', or 'test'.

        Returns:
            Scalar loss tensor.
        """
        x = batch['input']
        y = batch['target']
        t = self.hparams['out_steps']
        batch_size = x.shape[0]

        y_hat = self.model(x)
        y_hat = einops.rearrange(y_hat, 'b (t c) -> b t c', t=t)

        loss = self.criterion(y_hat, y)
        self.log(f'{stage}_loss', loss, batch_size=batch_size)

        # Denormalize before computing metrics
        datamodule = self.trainer.datamodule
        y = y * datamodule.target_std + datamodule.target_mean
        y_hat = y_hat * datamodule.target_std + datamodule.target_mean

        y = einops.rearrange(y, 'b t c -> (b t) c')
        y_hat = einops.rearrange(y_hat, 'b t c -> (b t) c')

        metrics = getattr(self, f'{stage}_metrics')
        metrics.update(y_hat, y)

        return loss

    def training_step(
        self, batch: Sample, batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        """Compute the training loss and additional metrics.

        Args:
            batch: The output of the DataLoader.
            batch_idx: Integer displaying index of this batch.
            dataloader_idx: Index of the current dataloader.

        Returns:
            The loss tensor.
        """
        return self._shared_step(batch, batch_idx, 'train')

    def validation_step(
        self, batch: Sample, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """Compute the validation loss and additional metrics.

        Args:
            batch: The output of the DataLoader.
            batch_idx: Integer displaying index of this batch.
            dataloader_idx: Index of the current dataloader.
        """
        self._shared_step(batch, batch_idx, 'val')

    def test_step(self, batch: Sample, batch_idx: int, dataloader_idx: int = 0) -> None:
        """Compute the test loss and additional metrics.

        Args:
            batch: The output of the DataLoader.
            batch_idx: Integer displaying index of this batch.
            dataloader_idx: Index of the current dataloader.
        """
        self._shared_step(batch, batch_idx, 'test')

    def predict_step(
        self, batch: Sample, batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        """Compute predicted values.

        Args:
            batch: The output of the DataLoader.
            batch_idx: Integer displaying index of this batch.
            dataloader_idx: Index of the current dataloader.

        Returns:
            Predicted values of shape *(B, T, C)*.
        """
        x = batch['input']
        t = self.hparams['out_steps']

        y_hat = self.model(x)
        y_hat = einops.rearrange(y_hat, 'b (t c) -> b t c', t=t)

        # Denormalize before returning predictions
        datamodule = self.trainer.datamodule
        y_hat = y_hat * datamodule.target_std + datamodule.target_mean

        return y_hat
