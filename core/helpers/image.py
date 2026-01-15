from typing import Iterable

import torch
from jaxtyping import Float
from torch import Tensor


def compute_running_image_seq_mean_std(
    dataloader: Iterable[Float[Tensor, "B C H W"]],
) -> tuple[Float[Tensor, "C"], Float[Tensor, "C"]]:
    """
    Compute the mean and standard deviation of images in a dataloader.

    Assume images are batched
    Assume images are in (B, C, H, W) format
    """
    running_mean = torch.zeros(3)
    running_m2 = torch.zeros(3)
    total_n = 0

    for images in dataloader:
        batch_n = images.size(0) * images.size(2) * images.size(3)  # B * H * W
        batch_pixels = images.permute(1, 0, 2, 3).reshape(3, -1)  # C x (B*H*W)

        batch_mean = batch_pixels.mean(dim=1)
        batch_m2 = ((batch_pixels - batch_mean[:, None]) ** 2).sum(dim=1)

        if total_n == 0:
            running_mean = batch_mean
            running_m2 = batch_m2
            total_n = batch_n
        else:
            total_n += batch_n
            delta = batch_mean - running_mean

            running_mean = running_mean + delta * (batch_n / total_n)
            running_m2 = (
                running_m2
                + batch_m2
                + (delta**2) * ((total_n - batch_n) * batch_n / total_n)
            )

    variance = running_m2 / (total_n - 1)
    std = variance.sqrt()

    return running_mean, std
