from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar, Union

import torch
from torch import nn

from core.types.protocol import TensorFlattable

InputType = TypeVar("InputType")
TargetType = TypeVar("TargetType")
OutputType = TypeVar("OutputType")
EncodedTargetType = TypeVar("EncodedTargetType")
LossType = TypeVar("LossType")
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
BatchInputType = TypeVar("BatchInputType", bound=TensorFlattable)
BatchTargetType = TypeVar("BatchTargetType")
BatchOutputType = TypeVar("BatchOutputType", bound=TensorFlattable)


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


class ModelEncoder(Generic[TargetType, EncodedTargetType]):
    def __call__(self, tgt: TargetType) -> EncodedTargetType:
        raise NotImplementedError


class ModelLoss(Generic[OutputType, EncodedTargetType, LossType], nn.Module):
    def forward(self, output: OutputType, target: EncodedTargetType) -> LossType:
        raise NotImplementedError
