from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, Literal, overload

from jaxtyping import Float
from torch import Tensor, nn

from core.types.generics import (
    EncodedTargetType,
    InputType,
    OutputType,
    PredictionType,
    TargetType,
)


class TargetEncoder(Generic[TargetType, OutputType]):
    def __call__(self, target: TargetType) -> OutputType:
        raise NotImplementedError


class OutputDecoder(Generic[OutputType, PredictionType]):
    def __call__(self, output: OutputType) -> PredictionType:
        raise NotImplementedError


class ModelLoss(nn.Module, Generic[OutputType, EncodedTargetType]):
    def forward(self, output: OutputType, target: EncodedTargetType) -> Tensor:
        raise NotImplementedError


class Model(
    nn.Module,
    ABC,
    Generic[InputType, OutputType, TargetType, EncodedTargetType, PredictionType],
):
    @abstractmethod
    def encode(self, target: TargetType) -> EncodedTargetType: ...

    @abstractmethod
    def decode(self, output: OutputType) -> PredictionType: ...

    @abstractmethod
    def loss(
        self, output: OutputType, target: EncodedTargetType
    ) -> Float[Tensor, ""]: ...

    def __call__(self, x: InputType, training: bool) -> OutputType:
        return super().__call__(x, training)

    @abstractmethod
    def forward(self, x: InputType, training: bool) -> OutputType: ...

    def training_step(self, x: InputType, target: TargetType) -> Tensor:
        output = self(x, training=True)
        encoded_target = self.encode(target)
        loss = self.loss(output, encoded_target)
        return loss

    def predict(self, x: InputType) -> PredictionType:
        return self.decode(self(x, training=False))
