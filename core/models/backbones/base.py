from typing import Mapping, Protocol, TypeVar, runtime_checkable

from torch import nn

from core.types.generics import InputType, OutputType
from core.types.model import BaseModule

LevelType = TypeVar("LevelType")


class Backbone(BaseModule[InputType, OutputType]):
    @property
    def spatial_dims(self) -> tuple[int, ...] | None:
        raise NotImplementedError


@runtime_checkable
class _MultilevelFeatureExtractorProtocol(Protocol[InputType, OutputType, LevelType]):
    def extract_multi_level_features(
        self, x: InputType
    ) -> Mapping[LevelType, OutputType]:
        raise NotImplementedError


class MultilevelFeatureExtractor(
    nn.Module,
    _MultilevelFeatureExtractorProtocol[InputType, OutputType, LevelType],
):
    pass


T_in_contra = TypeVar("T_in_contra", contravariant=True)
T_out_co = TypeVar("T_out_co", covariant=True)


@runtime_checkable
class _FeatureExtractorProtocol(Protocol[T_in_contra, T_out_co]):
    @property
    def num_out_channels(self) -> int:
        raise NotImplementedError

    @property
    def num_in_channels(self) -> int:
        raise NotImplementedError

    def extract_canonical_features(self, x: T_in_contra) -> T_out_co:
        raise NotImplementedError


class FeatureExtractor(
    nn.Module,
    _FeatureExtractorProtocol[T_in_contra, T_out_co],
):
    pass
