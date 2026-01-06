from __future__ import annotations

from typing import Callable, TypeVar

from core.types.model import TargetEncoder

TargetType = TypeVar("TargetType")
EncodedTargetType = TypeVar("EncodedTargetType")


class LambdaEncoder(TargetEncoder[TargetType, EncodedTargetType]):
    def __init__(self, encode_fn: Callable[[TargetType], EncodedTargetType]):
        super().__init__()
        self.encode_fn = encode_fn

    def __call__(self, target: TargetType) -> EncodedTargetType:
        return self.encode_fn(target)
