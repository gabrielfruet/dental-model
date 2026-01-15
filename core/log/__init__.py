import rich
from ignite.engine import Engine, Events
from rich.tree import Tree

from .logging import setup_logging

__all__ = ["setup_logging", "EpochSummaryLogger"]


def build_tree(data, tree_name: str, tree=None):
    if tree is None:
        tree = Tree(tree_name)

    leaves = {k: v for k, v in data.items() if not isinstance(v, dict)}
    branches = {k: v for k, v in data.items() if isinstance(v, dict)}

    # 2. Calculate max length of keys in this level for alignment
    #    (We add a small buffer of 2 spaces)
    max_len = max([len(k) for k in leaves.keys()], default=0) + 2

    for key, value in leaves.items():
        # Format floats to 4 decimal places
        val_str = f"{value:.4f}" if isinstance(value, float) else str(value)
        # Pad the key using ljust (<)
        label = f"{key:<{max_len}} : [cyan]{val_str}[/]"
        tree.add(label)

    # 4. Add branches (recurse)
    for key, value in branches.items():
        branch = tree.add(f"[bold yellow]{key}[/]")
        build_tree(value, tree_name, branch)
    return tree


class EpochSummaryLogger:
    """Logger to log epoch summary after evaluation."""

    def __init__(self, epochs: int):
        self.epochs = epochs

    @staticmethod
    def _filter_metrics(
        metrics,
        metric_names: str | list[str] | None,
        exclude_metric_names: list[str] | None,
    ):
        if metric_names is None or metric_names == "all":
            filtered = metrics
        else:
            filtered = {name: metrics[name] for name in metric_names if name in metrics}

        if exclude_metric_names:
            filtered = {
                name: value
                for name, value in filtered.items()
                if name not in exclude_metric_names
            }

        return filtered

    def attach(
        self,
        engine,
        metric_names: str | list[str] | None = None,
        exclude_metric_names: list[str] | None = None,
        event_name=Events.EPOCH_COMPLETED,
    ):
        @engine.on(event_name)
        def log_epoch_summary(engine: Engine):
            epoch = engine.state.epoch
            filtered_metrics = self._filter_metrics(
                engine.state.metrics, metric_names, exclude_metric_names
            )

            tree = build_tree(
                filtered_metrics,
                f"Epoch {epoch} Summary",
            )
            rich.print(tree)
