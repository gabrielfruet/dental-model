from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import rich
import torch
from ignite.engine import Engine, Events
from ignite.handlers import Checkpoint, ModelCheckpoint, global_step_from_engine


class ExperimentMetadata:
    """Helper to allow Ignite to save/load raw data (lists, ints, strings)"""

    def __init__(self, **kwargs):
        self.data = kwargs

    def state_dict(self):
        return self.data

    def load_state_dict(self, state_dict):
        self.data.update(state_dict)

    def __getitem__(self, key):
        return self.data[key]


def load_checkpoint(
    checkpoint_path: Path | None,
    serializables: dict[str, Any],
    strict: bool = True,
):
    if checkpoint_path is None:
        return

    checkpoint = torch.load(checkpoint_path)

    Checkpoint.load_objects(
        to_load=serializables,
        checkpoint=checkpoint,
        strict=strict,
    )
    rich.print(f"Loaded checkpoint from {checkpoint_path}")


def checkpoint_saver(
    engine: Engine,
    serializables: dict[str, Any],
    dirname: str,
    filename_prefix: str,
    score_function: Callable[[Engine], float] | None = None,
    n_saved: int = 3,
    event: Any = Events.EPOCH_COMPLETED,
):
    checkpoint_handler = ModelCheckpoint(
        dirname=dirname,
        filename_prefix=filename_prefix,
        n_saved=n_saved,
        create_dir=True,
        require_empty=False,
        score_function=score_function,
        global_step_transform=global_step_from_engine(engine),
    )

    engine.add_event_handler(
        event,
        checkpoint_handler,
        serializables,
    )
