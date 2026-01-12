from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Union

import torch
from torch import Tensor
from torch.utils._pytree import tree_flatten
from torchvision import tv_tensors
from typing_extensions import Self

from core.ops.functional.classification import (
    class_probs_to_predicted_labels,
    label_to_class_probs,
    logits_to_class_probs,
)
from core.tv_tensors.dispatchers import smart_stack, smart_stack_dispatcher


class Label(tv_tensors.TVTensor):
    num_classes: int

    @classmethod
    def _wrap(
        cls,
        tensor: torch.Tensor,
        *,
        num_classes: int,
    ) -> Label:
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
        first_label_from_args = next(x for x in flat_params if isinstance(x, cls))
        num_classes = first_label_from_args.num_classes

        if isinstance(output, torch.Tensor) and not isinstance(output, cls):
            output = cls._wrap(output, num_classes=num_classes)
        elif isinstance(output, (tuple, list)):
            output = type(output)(
                [cls._wrap(part, num_classes=num_classes) for part in output]
            )
        return output

    def to_class_probs(self) -> ClassProbabilities:
        return ClassProbabilities._wrap(
            label_to_class_probs(self, num_classes=self.num_classes),
            num_classes=self.num_classes,
        )

    def __repr__(self, *, tensor_contents: Any = None) -> str:  # type: ignore[override]
        return self._make_repr(num_classes=self.num_classes)


class ClassLogits(tv_tensors.TVTensor):
    num_classes: int

    def to_class_probs(self) -> ClassProbabilities:
        probs = logits_to_class_probs(self, num_classes=self.num_classes)
        return ClassProbabilities._wrap(probs, num_classes=self.num_classes)

    @classmethod
    def _wrap(
        cls,
        tensor: torch.Tensor,
        *,
        num_classes: int,
    ) -> Self:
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
    ) -> Self:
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
        first_label_from_args = next(x for x in flat_params if isinstance(x, cls))
        num_classes = first_label_from_args.num_classes

        if isinstance(output, torch.Tensor) and not isinstance(output, cls):
            output = cls._wrap(output, num_classes=num_classes)
        elif isinstance(output, (tuple, list)):
            output = type(output)(
                [cls._wrap(part, num_classes=num_classes) for part in output]
            )
        return output

    def __repr__(self, *, tensor_contents: Any = None) -> str:  # type: ignore[override]
        return self._make_repr(num_classes=self.num_classes)


class ClassProbabilities(tv_tensors.TVTensor):
    num_classes: int

    def to_predicted_labels(self) -> tuple[Tensor, Label]:
        probs, labels = class_probs_to_predicted_labels(
            self, num_classes=self.num_classes
        )
        return probs, Label._wrap(labels, num_classes=self.num_classes)

    @classmethod
    def _wrap(
        cls,
        tensor: torch.Tensor,
        *,
        num_classes: int,
    ) -> Self:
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
    ) -> Self:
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
        first_label_from_args = next(x for x in flat_params if isinstance(x, cls))
        num_classes = first_label_from_args.num_classes

        if isinstance(output, torch.Tensor) and not isinstance(output, cls):
            output = cls._wrap(output, num_classes=num_classes)
        elif isinstance(output, (tuple, list)):
            output = type(output)(
                [cls._wrap(part, num_classes=num_classes) for part in output]
            )
        return output

    def __repr__(self, *, tensor_contents: Any = None) -> str:  # type: ignore[override]
        return self._make_repr(num_classes=self.num_classes)


@smart_stack_dispatcher.register(Label)
def label_stack(elem_type: type, xs: tuple[Label], dim: int = 0) -> Label:
    return Label._wrap(
        torch.stack(xs, dim=dim),
        num_classes=xs[0].num_classes,
    )


@smart_stack_dispatcher.register(ClassLogits)
def class_logits_stack(
    elem_type: type, xs: tuple[ClassLogits], dim: int = 0
) -> ClassLogits:
    return ClassLogits._wrap(
        torch.stack(xs, dim=dim),
        num_classes=xs[0].num_classes,
    )


@smart_stack_dispatcher.register(ClassProbabilities)
def class_probabilities_stack(
    elem_type: type, xs: tuple[ClassProbabilities], dim: int = 0
) -> ClassProbabilities:
    return ClassProbabilities._wrap(
        torch.stack(xs, dim=dim),
        num_classes=xs[0].num_classes,
    )
