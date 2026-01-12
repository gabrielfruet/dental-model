import torch
from jaxtyping import Float
from torch import Tensor

from core.types import typechecker


@typechecker
def unnormalize_image(
    image: Float[Tensor, "... C H W"],
    mean: torch.Tensor,
    std: torch.Tensor,
) -> Float[Tensor, "... C H W"]:
    """
    Unnormalize a tensor image with mean and standard deviation.
    """
    img = image * std.view(3, 1, 1)
    img = img + mean.view(3, 1, 1)
    img = img.clamp(0, 1)
    return img
