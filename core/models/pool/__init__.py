from torch import Tensor, nn

from core.types.model import BaseModule


class GlobalAveragePool(BaseModule):
    """
    Global Average Pooling layer. Averages the input tensor over the specified dimensions.

    Args:
        dims (tuple[int]): Dimensions over which to compute the mean.
    """

    def __init__(self, dims: tuple[int, ...] | None) -> None:
        super().__init__()
        if dims is None:
            raise ValueError("dims must be specified for GlobalAveragePool")

        self.dims = dims

    def forward(self, x: Tensor) -> Tensor:
        return x.mean(dim=self.dims, keepdim=False)
