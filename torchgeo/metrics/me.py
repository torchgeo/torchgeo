# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Mean Error (ME)."""

from collections.abc import Sequence
from typing import Any

import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from torch import Tensor
from torchmetrics import Metric


class MeanError(Metric):
    r"""Compute mean error (ME), or simply bias.

    .. math::

       \text{ME}_l = \frac{1}{TIJ} \sum_t^T \sum_i^I \sum_j^J w(i)\left(f_{t,l,i,j} - o_{t,i,j}\right)

    Where:

    =========  ====================  =================
    Symbol     Range                 Description
    =========  ====================  =================
    :math:`f`                        Forecast
    :math:`o`                        Observation
    :math:`w`                        Latitude weight
    :math:`t`  :math:`1, \ldots, T`  Verification time
    :math:`l`  :math:`1, \ldots, L`  Lead time
    :math:`i`  :math:`1, \ldots, I`  Latitude index
    :math:`j`  :math:`1, \ldots, J`  Longitude index
    =========  ====================  =================

    For more details on this formulation, see equations 6 and 7 in:

    * https://arxiv.org/abs/2308.15560

    .. versionadded:: 0.11
    """

    is_differentiable = True
    higher_is_better = None
    full_state_update = False

    weights: Tensor
    se: Tensor
    total: Tensor

    def __init__(
        self, num_outputs: tuple[int, ...], weights: Tensor | None = None, **kwargs: Any
    ) -> None:
        r"""Initialize a new MeanError instance.

        Args:
            num_outputs: Dimensions of output metric after mean across
                :math:`t`, :math:`i`, and :math:`j` dimensions.
            weights: Weights to multiply with squared error before mean.
        """
        super().__init__(**kwargs)

        weights = torch.tensor(1) if weights is None else weights
        self.register_buffer('weights', weights)

        self.add_state('se', default=torch.zeros(num_outputs), dist_reduce_fx='sum')
        self.add_state('total', default=torch.tensor(0), dist_reduce_fx='sum')

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Update state with predictions and targets.

        Args:
            preds: Forecast of shape [:math:`B`, ..., :math:`H`, :math:`W`].
            target: Observations of shape [:math:`B`, ..., :math:`H`, :math:`W`].
        """
        self.se += torch.sum(self.weights * (preds - target), dim=[0, -2, -1])
        self.total += preds.shape[0] * preds.shape[-2] * preds.shape[-1]

    def compute(self) -> Tensor:
        """Compute mean error over state.

        Returns:
            Mean error.
        """
        return self.se / self.total

    def plot(
        self, val: Tensor | Sequence[Tensor] | None = None, ax: Axes | None = None
    ) -> tuple[Figure, Axes]:
        """Plot a single or multiple values from the metric.

        Args:
            val: The output of :meth:`MeanError.compute` or a list of these
                results. If *val* is not provided, will automatically call
                :meth:`MeanError.compute` and plot that result.
            ax: A matplotlib axis object. If provided will add plot to that axis.

        Returns:
            The resulting figure and axis.
        """
        return self._plot(val, ax)  # ty: ignore[invalid-explicit-return]
