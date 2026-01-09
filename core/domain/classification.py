from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils._pytree import tree_flatten
from torchvision import tv_tensors
from typing_extensions import Self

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
        return label_to_class_probs(self)

    def __repr__(self, *, tensor_contents: Any = None) -> str:  # type: ignore[override]
        return self._make_repr(num_classes=self.num_classes)


class ClassLogits(tv_tensors.TVTensor):
    num_classes: int

    def to_class_probs(self) -> ClassProbabilities:
        if self.num_classes == 2:
            return binary_logits_to_probs(self)
        else:
            return multiclass_logits_to_probs(self)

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
        if self.shape[-1] == 1 and self.num_classes == 2:
            probs_n_cls = torch.cat((1 - self, self), dim=-1)
        else:
            probs_n_cls = self

        probs, predicted = probs_n_cls.max(dim=-1)

        return probs, Label._wrap(predicted, num_classes=self.num_classes)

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


def label_to_class_probs(labels: Label) -> ClassProbabilities:
    """Convert integer labels to one-hot encoded labels."""
    one_hot = torch.zeros(
        (labels.size(0), labels.num_classes), device=labels.device, dtype=torch.float32
    )
    one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
    return ClassProbabilities._wrap(one_hot, num_classes=labels.num_classes)


def binary_logits_to_probs(logits: ClassLogits) -> ClassProbabilities:
    """Convert binary logits to class probabilities."""
    if logits.num_classes != 2:
        raise ValueError("logits.num_classes must be 2 for binary classification.")
    probs = torch.sigmoid(logits.squeeze(-1))
    probs = torch.stack([1 - probs, probs], dim=-1)
    return ClassProbabilities._wrap(probs, num_classes=2)


def multiclass_logits_to_probs(logits: ClassLogits) -> ClassProbabilities:
    """Convert multiclass logits to class probabilities."""
    if logits.num_classes <= 2:
        raise ValueError(
            "logits.num_classes must be greater than 2 for multiclass classification."
        )
    probs = F.softmax(logits, dim=-1)
    return ClassProbabilities._wrap(probs, num_classes=logits.num_classes)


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
