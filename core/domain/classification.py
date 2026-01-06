from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten
from torchvision import tv_tensors


class Label(tv_tensors.TVTensor):
    """:class:`torch.Tensor` subclass for bounding boxes with shape ``[N, 4]``.

    .. note::
        There should be only one :class:`~torchvision.tv_tensors.BoundingBoxes`
        instance per sample e.g. ``{"img": img, "bbox": BoundingBoxes(...)}``,
        although one :class:`~torchvision.tv_tensors.BoundingBoxes` object can
        contain multiple bounding boxes.

    Args:
        data: Any data that can be turned into a tensor with :func:`torch.as_tensor`.
        format (BoundingBoxFormat, str): Format of the bounding box.
        canvas_size (two-tuple of ints): Height and width of the corresponding image or video.
        dtype (torch.dtype, optional): Desired data type of the bounding box. If omitted, will be inferred from
            ``data``.
        device (torch.device, optional): Desired device of the bounding box. If omitted and ``data`` is a
            :class:`torch.Tensor`, the device is taken from it. Otherwise, the bounding box is constructed on the CPU.
        requires_grad (bool, optional): Whether autograd should record operations on the bounding box. If omitted and
            ``data`` is a :class:`torch.Tensor`, the value is taken from it. Otherwise, defaults to ``False``.
    """

    num_classes: int

    @classmethod
    def _wrap(
        cls,
        tensor: torch.Tensor,
        *,
        num_classes: int,
    ) -> Label:  # type: ignore[override]
        labels = tensor.as_subclass(cls)
        labels.num_classes = num_classes
        return labels

    def __new__(
        cls,
        data: Any,
        *,
        num_classes: int,
        dtype: Optional[torch.dtype] = None,
        device: Optional[Union[torch.device, str, int]] = None,
        requires_grad: Optional[bool] = None,
    ) -> Label:
        tensor = cls._to_tensor(
            data, dtype=dtype, device=device, requires_grad=requires_grad
        )
        return cls._wrap(tensor, num_classes=num_classes)

    @classmethod
    def _wrap_output(
        cls,
        output: torch.Tensor | Sequence[torch.Tensor],
        args: Sequence[Any] = (),
        kwargs: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        flat_params, _ = tree_flatten(args + (tuple(kwargs.values()) if kwargs else ()))  # type: ignore[operator]
        first_label_from_args = next(x for x in flat_params if isinstance(x, Label))
        num_classes = first_label_from_args.num_classes

        if isinstance(output, torch.Tensor) and not isinstance(output, Label):
            output = cls._wrap(output, num_classes=num_classes)
        elif isinstance(output, (tuple, list)):
            output = type(output)(
                [cls._wrap(part, num_classes=num_classes) for part in output]
            )
        return output

    def to_class_probs(self) -> ClassProbabilities:
        return label_to_class_probs(self)

    def __repr__(self, *, tensor_contents: Any = None) -> str:  # type: ignore[override]
        return self._make_repr(num_classes=self.num_classes)


class ClassProbabilities(tv_tensors.TVTensor):
    @classmethod
    def _wrap(
        cls,
        tensor: torch.Tensor,
    ) -> ClassProbabilities:  # type: ignore[override]
        labels = tensor.as_subclass(cls)
        return labels

    def to_label(self) -> Label:
        return Label._wrap(self.argmax(dim=1), num_classes=self.size(-1))

    def __new__(
        cls,
        data: Any,
        *,
        dtype: Optional[torch.dtype] = None,
        device: Optional[Union[torch.device, str, int]] = None,
        requires_grad: Optional[bool] = None,
    ) -> ClassProbabilities:
        tensor = cls._to_tensor(
            data, dtype=dtype, device=device, requires_grad=requires_grad
        )
        return cls._wrap(tensor)

    @classmethod
    def _wrap_output(
        cls,
        output: torch.Tensor | Sequence[torch.Tensor],
        args: Sequence[Any] = (),
        kwargs: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        flat_params, _ = tree_flatten(args + (tuple(kwargs.values()) if kwargs else ()))  # type: ignore[operator]
        first_label_from_args = next(x for x in flat_params if isinstance(x, Label))
        num_classes = first_label_from_args.num_classes

        if isinstance(output, torch.Tensor) and not isinstance(output, Label):
            output = cls._wrap(output)
        elif isinstance(output, (tuple, list)):
            output = type(output)([cls._wrap(part) for part in output])
        return output

    def __repr__(self, *, tensor_contents: Any = None) -> str:  # type: ignore[override]
        return self._make_repr()

    @property
    def num_classes(self) -> int:
        return self.size(-1)


class ClassLogits(ClassProbabilities):
    def to_class_probs(self) -> ClassProbabilities:
        return ClassProbabilities._wrap(F.softmax(self, dim=-1))


def label_to_class_probs(labels: Label) -> ClassProbabilities:
    """Convert integer labels to one-hot encoded labels."""
    one_hot = torch.zeros(
        (labels.size(0), labels.num_classes), device=labels.device, dtype=torch.float32
    )
    one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
    return ClassProbabilities._wrap(one_hot)
