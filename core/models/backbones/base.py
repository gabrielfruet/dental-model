from __future__ import annotations

from typing import Protocol, Sequence, TypeVar, runtime_checkable

LevelType = TypeVar("LevelType")
T_in = TypeVar("T_in", contravariant=True)
T_out = TypeVar("T_out", covariant=True)


@runtime_checkable
class Backbone(Protocol):
    @property
    def spatial_dims(self) -> tuple[int, ...] | None: ...


@runtime_checkable
class FeatureExtractor(Backbone, Protocol[T_in, T_out]):
    @property
    def num_in_channels(self) -> int: ...

    @property
    def num_out_channels(self) -> int: ...

    def extract_canonical_features(self, x: T_in) -> T_out: ...


@runtime_checkable
class MultilevelFeatureExtractor(FeatureExtractor[T_in, T_out], Protocol[T_in, T_out]):
    def extract_multi_level_features(self, x: T_in) -> Sequence[T_out]: ...
