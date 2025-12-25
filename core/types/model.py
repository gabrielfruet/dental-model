from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import torch
from torch import nn

InputType = TypeVar("InputType")
TargetType = TypeVar("TargetType")
OutputType = TypeVar("OutputType")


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


class Model(Generic[InputType, OutputType], nn.Module):
    def forward(self, input: InputType) -> OutputType:
        raise NotImplementedError


class ModelDecoder(Generic[OutputType, TargetType]):
    def __call__(self, output: OutputType) -> TargetType:
        raise NotImplementedError


class ModelEncoder(Generic[TargetType, OutputType]):
    def __call__(self, tgt: TargetType) -> OutputType:
        raise NotImplementedError
