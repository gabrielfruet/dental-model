from typing import Generic, Protocol, TypedDict, TypeVar

from tensordict import TensorDictBase
from torch import Tensor, nn

T = TypeVar("T")


class FeatureMap(TypedDict, Generic[T]):
    levels: dict[T, Tensor]


class BackboneBase(nn.Module, Generic[T]):
    def forward(self, x: TensorDictBase | Tensor) -> FeatureMap[T]:
        raise NotImplementedError


class FeatureProvider(BackboneBase[T]):
    @property
    def num_out_channels(self) -> int: ...

    @property
    def num_in_channels(self) -> int: ...

    def extract_canonical_features(self, x: TensorDictBase | Tensor) -> Tensor:
        raise NotImplementedError
