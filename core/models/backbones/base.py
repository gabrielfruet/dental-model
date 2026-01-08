from typing import Mapping, Protocol, TypeVar, runtime_checkable

from core.types.generics import InputType, OutputType
from core.types.model import BaseModule

LevelType = TypeVar("LevelType")


class Backbone(BaseModule[InputType, OutputType]):
    @property
    def spatial_dims(self) -> tuple[int, ...] | None:
        raise NotImplementedError


@runtime_checkable
class MultiLevelBackbone(Protocol[InputType, OutputType, LevelType]):
    def extract_multi_level_features(
        self, x: InputType
    ) -> Mapping[LevelType, OutputType]:
        raise NotImplementedError


@runtime_checkable
class FeatureProvider(Protocol[InputType, OutputType]):
    @property
    def num_out_channels(self) -> int:
        raise NotImplementedError

    @property
    def num_in_channels(self) -> int:
        raise NotImplementedError

    def extract_canonical_features(self, x: InputType) -> OutputType:
        raise NotImplementedError
