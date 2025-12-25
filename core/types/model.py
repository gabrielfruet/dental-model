from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import torch
from torch import nn
from typing_extensions import Self

InputType = TypeVar("InputType")
TargetType = TypeVar("TargetType")
OutputType = TypeVar("OutputType")
LossType = TypeVar("LossType")


@dataclass(frozen=True)
class TypedTensor:
    tensor: torch.Tensor

    def to(self, device: torch.device) -> Self:
        return self.__class__(tensor=self.tensor.to(device))


@dataclass(frozen=True)
class SampleData(Generic[InputType, TargetType]):
    input: InputType
    target: TargetType | None = None


@dataclass(frozen=True)
class SingleInput(Generic[InputType, TargetType]):
    input: InputType
    target: TargetType


SingleInputType = TypeVar("SingleInputType")
SingleTargetType = TypeVar("SingleTargetType")
BatchInputType = TypeVar("BatchInputType")
BatchTargetType = TypeVar("BatchTargetType")


class CollateFunction(
    Generic[SingleInputType, SingleTargetType, BatchInputType, BatchTargetType]
):
    def __call__(
        self, batch: list[SingleInput[SingleInputType, SingleTargetType]]
    ) -> SampleData[BatchInputType, BatchTargetType]:
        raise NotImplementedError


@dataclass(frozen=True)
class BatchInput(Generic[InputType, TargetType]):
    input: InputType
    target: TargetType | None = None

    def to(self, device: torch.device) -> BatchInput[InputType, TargetType]:
        raise NotImplementedError


@dataclass(frozen=True)
class BatchOutput(Generic[OutputType]):
    output: OutputType


class Dataset(torch.utils.data.Dataset, Generic[InputType, TargetType]):
    def __getitem__(self, index: int) -> SingleInput[InputType, TargetType]:
        raise NotImplementedError


class Model(Generic[InputType, OutputType], nn.Module):
    def forward(self, input: InputType) -> OutputType:
        raise NotImplementedError


class ModelDecoder(Generic[OutputType, TargetType]):
    def __call__(self, output: OutputType) -> TargetType:
        raise NotImplementedError


class ModelEncoder(Generic[TargetType, OutputType]):
    def __call__(self, tgt: TargetType) -> OutputType:
        raise NotImplementedError


class ModelLoss(Generic[OutputType, TargetType, LossType], nn.Module):
    def forward(self, output: OutputType, target: TargetType) -> LossType:
        raise NotImplementedError
