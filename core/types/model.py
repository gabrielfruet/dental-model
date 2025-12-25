from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import torch
from torch import nn
from typing_extensions import Self

from .protocol import AsTensors
from .utils import dataclass_as_tensors, dataclass_tensors_to_device

InputType = TypeVar("InputType")
TargetType = TypeVar("TargetType")
OutputType = TypeVar("OutputType")
LossType = TypeVar("LossType")


@dataclass(frozen=True)
class TypedTensor:
    tensor: torch.Tensor

    def to(self: Self, device: torch.device) -> Self:
        return dataclass_tensors_to_device(self, device)

    def as_tensors(self) -> tuple[torch.Tensor, ...]:
        return dataclass_as_tensors(self)


SampleInputType = TypeVar("SampleInputType")
SampleTargetType = TypeVar("SampleTargetType")


@dataclass(frozen=True)
class SampleData(Generic[SampleInputType, SampleTargetType]):
    input: SampleInputType
    target: SampleTargetType


@dataclass(frozen=True)
class SingleInput(Generic[InputType, TargetType]):
    input: InputType
    target: TargetType


SingleInputType = TypeVar("SingleInputType")
SingleTargetType = TypeVar("SingleTargetType")
BatchInputType = TypeVar("BatchInputType", bound=AsTensors)
BatchTargetType = TypeVar("BatchTargetType")
BatchOutputType = TypeVar("BatchOutputType", bound=AsTensors)


@dataclass(frozen=True)
class BatchInput(Generic[BatchInputType, BatchTargetType]):
    input: BatchInputType
    target: BatchTargetType

    def to(self, device: torch.device) -> BatchInput[BatchInputType, BatchTargetType]:
        raise NotImplementedError


class CollateFunction(
    Generic[SingleInputType, SingleTargetType, BatchInputType, BatchTargetType]
):
    def __call__(
        self, batch: list[SingleInput[SingleInputType, SingleTargetType]]
    ) -> BatchInput[BatchInputType, BatchTargetType]:
        raise NotImplementedError


@dataclass(frozen=True)
class BatchOutput(Generic[BatchOutputType]):
    output: BatchOutputType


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
