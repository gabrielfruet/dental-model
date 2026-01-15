from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import rich
import torch
from ignite.engine import Engine, Events
from ignite.handlers import Checkpoint, ModelCheckpoint, global_step_from_engine


def load_checkpoint(
    checkpoint_path: Path | None,
    serializables: dict[str, Any],
):
    if checkpoint_path is None:
        return

    checkpoint = torch.load(checkpoint_path)

    Checkpoint.load_objects(
        to_load=serializables,
        checkpoint=checkpoint,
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
