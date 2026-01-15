from typing import Callable

import yaml
from ignite.engine import Engine, Events
from ignite.handlers import ParamScheduler, TensorboardLogger, global_step_from_engine
from ignite.handlers.tensorboard_logger import OutputHandler
from torch import nn
from torch.optim import Optimizer

from core.log.module import (
    flatten_dict,
    ignite_scheduler_configuration,
    optimizer_hparams,
    summarize_module_tree,
)


def create_steps_per_epoch_logger(
    logger: TensorboardLogger,
    event: Events = Events.ITERATION_COMPLETED,
) -> Callable[[Engine], None]:
    def _log_steps(engine: Engine):
        logger.add_scalar(
            "epoch",
            engine.state.epoch,
            global_step=global_step_from_engine(engine)(engine, event),
        )

    return _log_steps


def training_speed(engine: Engine):
    assert engine.state.epoch_length is not None
    assert engine.state.times is not None
    assert "EPOCH_COMPLETED" in engine.state.times

    speed = engine.state.epoch_length / engine.state.times["EPOCH_COMPLETED"]

    engine.state.metrics["speed"] = speed


def setup_tblogger(
    trainer: Engine,
    evaluator: Engine,
    logdir: str,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: ParamScheduler,
    module_tree_maxdepth: int = 3,
    train_metric_names: list[str] | str = "all",
    val_metric_names: list[str] | str = "all",
) -> TensorboardLogger:
    logger = TensorboardLogger(
        log_dir=logdir,
    )

    logger.attach(
        trainer,
        log_handler=OutputHandler(
            tag="train",
            output_transform=lambda loss: {"loss": loss},
            global_step_transform=global_step_from_engine(trainer),
        ),
        event_name=Events.ITERATION_COMPLETED,
    )
    trainer.add_event_handler(
        Events.ITERATION_COMPLETED, create_steps_per_epoch_logger(logger)
    )

    logger.attach_opt_params_handler(
        trainer, event_name=Events.EPOCH_STARTED, optimizer=optimizer, param_name="lr"
    )

    logger.attach(
        trainer,
        log_handler=OutputHandler(
            tag="train",
            metric_names=train_metric_names,
            global_step_transform=global_step_from_engine(trainer),
        ),
        event_name=Events.EPOCH_STARTED,
    )

    logger.attach(
        evaluator,
        log_handler=OutputHandler(
            tag="val",
            metric_names=val_metric_names,
            global_step_transform=global_step_from_engine(trainer),
        ),
        event_name=Events.EPOCH_COMPLETED,
    )

    scheduler_config = ignite_scheduler_configuration(scheduler)

    logger.writer.add_text(
        "scheduler_configuration",
        yaml.dump(scheduler_config, sort_keys=False),
        global_step=0,
    )

    optimizer_params = flatten_dict(
        optimizer_hparams(optimizer, group=None), parent_key="optimizer"
    )

    logger.writer.add_hparams(
        hparam_dict=optimizer_params,
        metric_dict={},
        global_step=0,
    )

    summary = summarize_module_tree(model, max_depth=module_tree_maxdepth)

    logger.writer.add_text(
        "model_summary",
        yaml.dump(summary, sort_keys=False),
        global_step=0,
    )

    trainer.add_event_handler(Events.EPOCH_COMPLETED, training_speed)

    return logger
