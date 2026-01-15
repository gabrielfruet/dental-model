import json
from ast import Name
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any, Mapping, NamedTuple, Sequence
from unittest.mock import Base

import rich
import torch
from ignite.handlers.param_scheduler import BaseParamScheduler, ConcatScheduler
from rich.table import Table
from torch import nn


def _is_jsonable_leaf(v: Any) -> bool:
    return isinstance(v, (str, int, float, bool, type(None)))


def _serialize_public_attrs(obj: Any) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for k, v in obj.__dict__.items():
        if k.startswith("_"):
            continue
        if _is_jsonable_leaf(v):
            attrs[k] = v
        elif isinstance(v, (Sequence, Mapping)) and not isinstance(v, (str, bytes)):
            try:
                json.dumps(v)
                attrs[k] = v
            except Exception:
                continue
    return attrs


def summarize_module_tree(
    module: nn.Module,
    name: str = "model",
    depth: int = 0,
    max_depth: int = 6,
    include_parameters: bool = False,
    include_buffers: bool = False,
    include_attrs_with_type: list[type] | None = None,
) -> dict[str, Any]:
    include_attrs_with_type = include_attrs_with_type or [int, float, str, bool]

    def param_counts(m: nn.Module) -> dict[str, int]:
        total = sum(p.numel() for p in m.parameters())
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    public_attrs = _serialize_public_attrs(module)
    filtered_attrs = {
        k: v
        for k, v in public_attrs.items()
        if any(isinstance(v, t) for t in include_attrs_with_type)
    }

    info: dict[str, Any] = {
        "name": name,
        "type": module.__class__.__name__,
        "param_counts": param_counts(module),
        "trainable": any(p.requires_grad for p in module.parameters()),
        "attrs": filtered_attrs,
    }

    if include_parameters:
        info["parameters"] = [
            {
                "name": n,
                "shape": list(p.shape),
                "requires_grad": p.requires_grad,
            }
            for n, p in module.named_parameters(recurse=False)
        ]

    if include_buffers:
        info["buffers"] = [
            {"name": n, "shape": list(b.shape)}
            for n, b in module.named_buffers(recurse=False)
        ]

    if depth < max_depth:
        info["children"] = [
            summarize_module_tree(
                child,
                name=child_name,
                depth=depth + 1,
                max_depth=max_depth,
                include_parameters=include_parameters,
                include_buffers=include_buffers,
            )
            for child_name, child in module.named_children()
        ]

    return info


def _format_number(num: float) -> str:
    for unit in ["", "K", "M", "B"]:
        if abs(num) < 1000:
            return f"{num:.2f}{unit}"
        num /= 1000
    return f"{num:.1f}T"


class ModelTree(NamedTuple):
    current: nn.Module
    children: dict[str, "ModelTree"]


def create_model_tree(
    module: nn.Module,
    depth: int = 0,
    maxdepth: int = 2,
) -> ModelTree:
    if depth > maxdepth:
        return ModelTree(current=module, children={})

    model_tree = ModelTree(current=module, children={})

    for child_name, child in module.named_children():
        model_tree.children[child_name] = create_model_tree(
            child, depth=depth + 1, maxdepth=maxdepth
        )

    return model_tree


class ModelSummaryRow(NamedTuple):
    name: str
    type: str
    param_counts: int
    trainable_counts: int
    unique_params: int
    is_trainable: bool


def model_tree_summary_row(tree: ModelTree, name: str) -> list[ModelSummaryRow]:
    outlist = []

    module = tree.current
    total_params = sum(p.numel() for p in module.parameters())
    trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    is_trainable = any(p.requires_grad for p in module.parameters())
    unique_params = total_params - sum(
        sum(p.numel() for p in child.current.parameters())
        for child in tree.children.values()
    )

    for child_name, child in tree.children.items():
        naming = f"{name}.{child_name}" if name else child_name
        outlist.extend(model_tree_summary_row(child, name=naming))

    outlist.append(
        ModelSummaryRow(
            name=name,
            type=module.__class__.__name__,
            param_counts=total_params,
            trainable_counts=trainable_params,
            unique_params=unique_params,
            is_trainable=is_trainable,
        )
    )

    return outlist


def model_summary(
    module: nn.Module,
    maxdepth: int = 2,
):
    flat_modules = create_model_tree(module, maxdepth=maxdepth)

    table = Table(
        title="Model Summary",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Layer Name", style="dim", width=40)
    table.add_column("Layer Type", style="dim", width=30)
    table.add_column("# Params (Total)", justify="right")
    table.add_column("# Params (Trainable)", justify="right")
    table.add_column("# Params (Unique)", justify="right")
    table.add_column("Trainable", justify="center")

    for row in reversed(model_tree_summary_row(flat_modules, name="model")):
        table.add_row(
            row.name,
            row.type,
            _format_number(row.param_counts),
            _format_number(row.trainable_counts),
            _format_number(row.unique_params),
            "Yes" if row.is_trainable else "No",
        )

    rich.print(table)


def flatten_dict(
    d: dict[str, Any],
    parent_key: str = "",
    sep: str = ".",
) -> dict[str, Any]:
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        elif isinstance(v, Iterable):
            for i, item in enumerate(v):
                item_key = f"{new_key}{sep}{i}"
                if isinstance(item, dict):
                    items.extend(flatten_dict(item, item_key, sep=sep).items())
                else:
                    items.append((item_key, item))
        else:
            items.append((new_key, v))
    return dict(items)


def optimizer_hparams(
    optim: torch.optim.Optimizer, group: int | None = 0
) -> dict[str, Any]:
    """
    Extract hyperparameters from a PyTorch optimizer.

    Args:
        optim (torch.optim.Optimizer): The optimizer instance.
        group (int | None): The parameter group index to extract hyperparameters from.
            If None, hyperparameters from all groups are returned with group indices as prefixes.
    Returns:
        dict[str, Any]: A dictionary of hyperparameters.
    """
    group = group if len(optim.param_groups) > 1 and group is None else 0

    if group is None:
        return flatten_dict(
            {
                f"group_{i}": optimizer_hparams(optim, group=i)
                for i, _ in enumerate(optim.param_groups)
            }
        )

    return {k: v for k, v in optim.param_groups[group].items() if k != "params"}


def ignite_scheduler_configuration(scheduler: BaseParamScheduler) -> dict[str, Any]:
    """
    Extract information from an Ignite learning rate scheduler.

    Args:
        scheduler (BaseParamScheduler): The Ignite learning rate scheduler instance.

    Returns:
        dict[str, Any]: A dictionary of scheduler information.
    """
    state_attrs = scheduler._state_attrs

    if isinstance(scheduler, ConcatScheduler):
        schedulers = scheduler.schedulers
        durations = scheduler.durations

        return {
            "type": "ConcatScheduler",
            "durations": durations,
            "schedulers": [
                ignite_scheduler_configuration(sched) for sched in schedulers
            ],
        }

    scheduler_config = {
        "type": scheduler.__class__.__name__,
        "state": {k: getattr(scheduler, k) for k in state_attrs},
    }

    return scheduler_config
