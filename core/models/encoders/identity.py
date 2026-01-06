from typing import TypeVar

from core.types.model import TargetEncoder

TargetType = TypeVar("TargetType")


class IdentityEncoder(TargetEncoder[TargetType, TargetType]):
    def __init__(self):
        super().__init__()

    def __call__(self, target: TargetType) -> TargetType:
        return target
