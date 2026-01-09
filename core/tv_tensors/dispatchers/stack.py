from functools import singledispatch
from typing import Any, Sequence, TypeVar, cast

import torch
from torch import Tensor
from torchvision import tv_tensors

T = TypeVar("T")


def smart_stack(xs: Sequence[T], dim: int = 0) -> T:
    return cast(T, smart_stack_dispatcher(xs[0], tuple(xs), dim=dim))


@singledispatch
def smart_stack_dispatcher(elem_type: type, xs: Any, dim: int = 0) -> Tensor:
    raise NotImplementedError()


@smart_stack_dispatcher.register(torch.Tensor)
def tensor_stack(elem_type: type, xs: tuple[Tensor], dim: int = 0) -> Tensor:
    return torch.stack(xs, dim=dim)


@smart_stack_dispatcher.register(tv_tensors.Image)
def image_stack(
    elem_type: type, xs: tuple[tv_tensors.Image], dim: int = 0
) -> tv_tensors.Image:
    return tv_tensors.Image(torch.stack(xs, dim=dim))


@smart_stack_dispatcher.register(tv_tensors.BoundingBoxes)
def bounding_boxes_stack(
    elem_type: type, xs: tuple[tv_tensors.BoundingBoxes], dim: int = 0
) -> tv_tensors.BoundingBoxes:
    template = xs[0]
    return tv_tensors.BoundingBoxes._wrap(
        torch.stack(xs, dim=dim),
        format=template.format,
        canvas_size=template.canvas_size,
    )
