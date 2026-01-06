from __future__ import annotations

from typing import Generic, TypeVar, Union

import attrs
import torch
from tensordict import TensorDict
from torch import Tensor, nn

InputType = TypeVar("InputType", bound=Union[TensorDict, Tensor])
OutputType = TypeVar("OutputType")
TargetType = TypeVar("TargetType")
PredictionType = TypeVar("PredictionType")
EncodedTargetType = TypeVar("EncodedTargetType")


@attrs.define
class TrainingSample(Generic[InputType, TargetType]):
    x: InputType
    target: TargetType


class TargetEncoder(Generic[TargetType, OutputType]):
    def __call__(self, target: TargetType) -> OutputType:
        raise NotImplementedError


class OutputDecoder(Generic[OutputType, PredictionType]):
    def __call__(self, output: OutputType) -> PredictionType:
        raise NotImplementedError


class ModelLoss(nn.Module, Generic[OutputType, EncodedTargetType]):
    def forward(self, output: OutputType, target: EncodedTargetType) -> Tensor:
        raise NotImplementedError


class BaseModule(
    nn.Module,
    Generic[InputType, OutputType, TargetType, EncodedTargetType, PredictionType],
):
    encoder: TargetEncoder[TargetType, EncodedTargetType]
    decoder: OutputDecoder[OutputType, PredictionType]
    loss: ModelLoss[OutputType, EncodedTargetType]

    def forward(
        self, x: InputType, target: TargetType | None, return_loss: bool
    ) -> PredictionType | Tensor:
        raise NotImplementedError

    def predict(self, x: InputType) -> PredictionType:
        raise NotImplementedError
