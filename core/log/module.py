import json
from ast import Name
from collections import OrderedDict
from typing import Any, Mapping, NamedTuple, Sequence

import rich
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
    include_parameters: bool = True,
    include_buffers: bool = False,
) -> dict[str, Any]:
    def param_counts(m: nn.Module) -> dict[str, int]:
        total = sum(p.numel() for p in m.parameters())
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    info: dict[str, Any] = {
        "name": name,
        "type": module.__class__.__name__,
        "param_counts": param_counts(module),
        "trainable": any(p.requires_grad for p in module.parameters()),
        "attrs": _serialize_public_attrs(module),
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
