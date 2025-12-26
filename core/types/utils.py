from dataclasses import fields, is_dataclass, replace
from typing import Any, TypeVar, cast

import torch


def dataclass_as_tensors(obj: object) -> tuple[torch.Tensor, ...]:
    """Convert all fields of a dataclass to tensors.

    Args:
        obj: A dataclass instance.

    Returns:
        A tuple of tensors corresponding to the fields of the dataclass.
    """
    if not is_dataclass(obj):
        raise ValueError("Input object must be a dataclass instance.")

    tensors = []

    for field in fields(obj):
        value = getattr(obj, field.name)
        if isinstance(value, torch.Tensor):
            tensors.append(value)
        elif hasattr(value, "as_tensors") and callable(value.as_tensors):
            tensors.extend(cast(tuple[torch.Tensor, ...], value.as_tensors()))
        else:
            raise TypeError(
                f"Field '{field.name}' is of unsupported type '{type(value)}'. "
                "Expected a torch.Tensor or an object implementing 'as_tensors()'."
            )

    return tuple(tensors)


T = TypeVar("T")


def dataclass_tensors_to_device(obj: T, device: torch.device) -> T:
    """Move all tensor fields of a dataclass to the specified device.

    Args:
        obj: A dataclass instance.
        device: The target device.

    Returns:
        A new dataclass instance with all tensor fields moved to the target device.
    """
    if not is_dataclass(obj):
        raise ValueError("Input object must be a dataclass instance.")

    field_values = {}

    for field in fields(obj):
        value = getattr(obj, field.name)
        if isinstance(value, torch.Tensor):
            field_values[field.name] = value.to(device)
        elif hasattr(value, "to") and callable(value.to):
            field_values[field.name] = value.to(device)
        else:
            field_values[field.name] = value

    return replace(cast(Any, obj), **field_values)
