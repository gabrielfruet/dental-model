from __future__ import annotations

from typing import NamedTuple, Tuple

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor

from core.types.check import jaxtypedchecker as typechecker


@typechecker
def label_to_class_probs(
    labels: Int[Tensor, "batch"], num_classes: int
) -> Float[Tensor, "batch classes"]:
    """Convert integer labels to one-hot encoded class probabilities.

    Returns a plain Tensor; callers that rely on TVTensor wrappers must rewrap themselves.
    """

    one_hot = torch.zeros(
        (labels.size(0), num_classes),
        device=labels.device,
        dtype=torch.float32,
    )
    one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
    return one_hot


@typechecker
def binary_logits_to_probs(
    logits: Float[Tensor, "batch 1"], num_classes: int
) -> Float[Tensor, "batch 2"]:
    """Convert binary logits to class probabilities.

    Returns a plain Tensor; callers that rely on TVTensor wrappers must rewrap themselves.
    """

    if num_classes != 2:
        raise ValueError("logits.num_classes must be 2 for binary classification.")

    probs = torch.sigmoid(logits.squeeze(-1))
    probs = torch.stack([1 - probs, probs], dim=-1)
    return probs


@typechecker
def multiclass_logits_to_probs(
    logits: Float[Tensor, "batch classes"], num_classes: int
) -> Float[Tensor, "batch classes"]:
    """Convert multiclass logits to class probabilities.

    Returns a plain Tensor; callers that rely on TVTensor wrappers must rewrap themselves.
    """

    if num_classes <= 2:
        raise ValueError(
            "logits.num_classes must be greater than 2 for multiclass classification."
        )
    probs = F.softmax(logits, dim=-1)
    return probs


@typechecker
def select_probs_by_labels(
    probs: Float[Tensor, "batch classes"],
    labels: Int[Tensor, "batch"],
) -> Float[Tensor, "batch"]:
    """Select class probabilities corresponding to the given labels."""
    selected_probs = probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return selected_probs


@typechecker
def logits_to_class_probs(
    logits: Float[Tensor, "batch classes"],
    num_classes: int,
) -> Float[Tensor, "batch classes"] | Float[Tensor, "batch 2"]:
    """Dispatch binary vs multiclass logits to probabilities."""
    if num_classes == 2:
        return binary_logits_to_probs(logits, num_classes=num_classes)
    return multiclass_logits_to_probs(logits, num_classes=num_classes)


@typechecker
class PredictedLabels(NamedTuple):
    predicted_probs: Float[Tensor, "batch"]
    predicted_cls_id: Int[Tensor, "123"]


@typechecker
def class_probs_to_predicted_labels(
    probs: Float[Tensor, "batch classes"],
    num_classes: int,
) -> PredictedLabels:
    """Convert class probabilities to predicted labels with confidences.

    Return:
        PredictedLabels: A named tuple containing:
            - top_probs: The highest class probabilities for each sample.
            - predicted: The predicted class labels (indices of the highest probabilities).
    """

    if probs.shape[-1] == 1 and num_classes == 2:
        probs_n_cls = torch.cat((1 - probs, probs), dim=-1)
    else:
        probs_n_cls = probs

    top_probs, predicted = probs_n_cls.max(dim=-1)
    return PredictedLabels(predicted_probs=top_probs, predicted_cls_id=predicted)
