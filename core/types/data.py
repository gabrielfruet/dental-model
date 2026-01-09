from __future__ import annotations

from enum import Enum
from typing import Generic, TypeVar

import attrs
from torch.utils.data import Dataset

from core.types.generics import InputType, TargetType


class DatasetSplit(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


@attrs.define
class TrainingSample(Generic[InputType, TargetType]):
    x: InputType
    target: TargetType


@attrs.define
class ClassMapping:
    class_to_index: dict[str, int]
    index_to_class: list[str]

    def __len__(self) -> int:
        return len(self.class_to_index)

    @property
    def num_classes(self) -> int:
        return len(self.class_to_index)

    @classmethod
    def from_classes(cls, classes: list[str]) -> ClassMapping:
        class_to_index = {cls_name: idx for idx, cls_name in enumerate(classes)}
        index_to_class = classes
        return cls(class_to_index=class_to_index, index_to_class=index_to_class)


DatasetOutputType = TypeVar("DatasetOutputType")


class TypedDataset(Dataset[DatasetOutputType]):
    class_mapping: ClassMapping
    pass
