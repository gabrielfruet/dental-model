from dataclasses import dataclass, fields, is_dataclass

import torch
from typing_extensions import Self

from core.types.utils import dataclass_as_tensors, dataclass_tensors_to_device


class SemanticTensor:
    __slots__ = ("tensor",)
    tensor: torch.Tensor

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError(
                f"Expected tensor to be a torch.Tensor, but got {type(self.tensor)}"
            )

    def to(self: Self, device: torch.device) -> Self:
        return type(self)(tensor=self.tensor.to(device))

    @classmethod
    def from_tensors(cls, *tensors: torch.Tensor) -> Self:
        return cls(tensor=tensors[0])

    def as_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.tensor,)


@dataclass(slots=True)
class SemanticTensorContainer:
    def __post_init__(self) -> None:
        for field in fields(self):
            name = field.name
            typ = field.type
            value = getattr(self, name)

            if not isinstance(typ, type):
                raise TypeError(
                    f"Field '{name}' has unsupported type '{typ}'. "
                    "Expected a concrete type."
                )

            if value is None:
                raise ValueError(f"Missing value for field '{name}'")

            if isinstance(value, torch.Tensor):
                if issubclass(typ, SemanticTensor):
                    value = typ.from_tensors(value)
                elif typ is torch.Tensor:
                    value = value

            object.__setattr__(self, name, value)

    @classmethod
    def from_tensors(cls, *tensors: torch.Tensor) -> Self:
        field_names = [field.name for field in fields(cls)]
        if len(tensors) != len(field_names):
            raise ValueError(
                f"Expected {len(field_names)} tensors, but got {len(tensors)}."
            )

        init_values = {}
        for name, tensor in zip(field_names, tensors):
            init_values[name] = tensor

        return cls(**init_values)

    def as_tensors(self) -> tuple[torch.Tensor, ...]:
        return dataclass_as_tensors(self)

    def to(self: Self, device: torch.device) -> Self:
        return dataclass_tensors_to_device(self, device)
