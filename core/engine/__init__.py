from typing import Any, Callable

import torch
from ignite.engine import Engine
from torch.optim import Optimizer

from core.types import Model, TrainingSample


def create_generic_evaluation_step(
    model: Model, device: torch.device, compute_loss: bool = True
) -> Callable[[Engine, TrainingSample], Any]:
    def _step(engine: Engine, batch: TrainingSample) -> dict[str, Any]:
        model.eval()
        result = {}
        with torch.no_grad():
            images = batch.x.to(device)
            labels = batch.target.to(device)
            output = model(images, training=False)

            result["input"] = images
            result["output"] = output
            result["target"] = labels

            if compute_loss:
                encoded_target = model.encode(labels)
                loss = model.loss(output, encoded_target)
                result["loss"] = loss.item()

        return result

    return _step


def create_generic_train_step(
    model: Model, optimizer: Optimizer, device: torch.device
) -> Callable[[Engine, TrainingSample], Any]:
    def _step(engine: Engine, batch: TrainingSample) -> dict[str, Any]:
        model.train()
        images = batch.x.to(device)
        labels = batch.target.to(device)

        optimizer.zero_grad()
        loss = model.training_step(images, target=labels)

        loss.backward()
        optimizer.step()
        return {"loss": loss.item()}

    return _step
