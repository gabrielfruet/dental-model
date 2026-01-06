from typing import Callable, TypeVar

from core.types.model import OutputDecoder

OutputType = TypeVar("OutputType")
PredictionType = TypeVar("PredictionType")


class LambdaDecoder(OutputDecoder[OutputType, PredictionType]):
    def __init__(self, decode_fn: Callable[[OutputType], PredictionType]):
        super().__init__()
        self.decode_fn = decode_fn

    def __call__(self, output: OutputType) -> PredictionType:
        return self.decode_fn(output)
