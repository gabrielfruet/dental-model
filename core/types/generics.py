from typing import Any, TypeVar, Union

from tensordict import TensorClass, TensorDict
from torch import Tensor

InputType = TypeVar(
    "InputType",
    bound=Union[TensorDict, Tensor, TensorClass, dict[Any, Tensor]],
)
OutputType = TypeVar("OutputType")
TargetType = TypeVar("TargetType")
PredictionType = TypeVar("PredictionType")
EncodedTargetType = TypeVar("EncodedTargetType")
