from typing import Callable

import cv2
import numpy as np
import torch
from ignite.engine import Engine
from ignite.handlers import TensorboardLogger
from torch import Tensor
from torchvision import tv_tensors
from torchvision.transforms import functional as TF

from core.domain.classification import Label
from core.models.classification.linear import LinearClassificationModel
from core.ops.functional.classification import (
    class_probs_to_predicted_labels,
)
from core.ops.functional.image import unnormalize_image
from core.types import ClassMapping, TrainingSample


def create_classification_image_logger(
    model: LinearClassificationModel,
    device: torch.device,
    val_batch: TrainingSample[tv_tensors.Image, Label],
    trainer: Engine,
    logger: TensorboardLogger,
    class_mapping: ClassMapping,
    mean: Tensor,
    std: Tensor,
    max_images: int = 16,
) -> Callable[[Engine], None]:
    def _log_images(
        engine: Engine,
    ):
        model.eval()
        with torch.no_grad():
            images = val_batch.x.to(device)
            labels = val_batch.target.to(device)
            probs = model.predict(images)
            predicted_labels = class_probs_to_predicted_labels(
                probs, num_classes=len(class_mapping)
            )

            predicted = predicted_labels.predicted_cls_id
            pred_probs = predicted_labels.predicted_probs

        from torchvision.utils import make_grid

        vis_imgs = []
        num_samples = min(max_images, images.size(0))

        for i in range(num_samples):
            # 1. Denormalize
            img = tv_tensors.Image(images[i].cpu())
            img = unnormalize_image(img, mean=mean, std=std)

            img_pil = TF.to_pil_image(img)
            img_np = np.array(img_pil)
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            # 3. Prepare Text
            gt_label = class_mapping.index_to_class[int(labels[i].item())]
            pred_label = class_mapping.index_to_class[int(predicted[i].item())]
            confidence = pred_probs[i].item()

            color = (0, 255, 0) if labels[i] == predicted[i] else (0, 0, 255)
            font = cv2.FONT_HERSHEY_DUPLEX

            # 4. Draw Header Box & Text
            cv2.rectangle(img_np, (0, 0), (img_np.shape[1], 45), (30, 30, 30), -1)
            cv2.putText(
                img_np,
                f"Pred: {pred_label} ({confidence:.1%})",
                (5, 20),
                font,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                img_np,
                f"GT:   {gt_label}",
                (5, 40),
                font,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            # 5. Convert
            vis_imgs.append(TF.to_tensor(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)))

        if vis_imgs:
            grid = make_grid(vis_imgs, nrow=4)
            logger.add_image("val/predictions", grid, global_step=trainer.state.epoch)

    return _log_images


def log_images_batches(
    tb_logger: TensorboardLogger,
    images: tv_tensors.Image,
    tag: str,
    global_step: int,
    mean: torch.Tensor,
    std: torch.Tensor,
):
    """Log a batch of images to TensorBoard, unnormalizing them if mean and std are provided."""

    from torchvision.utils import make_grid

    if images.ndim < 4:
        raise ValueError("Images tensor must have at least 4 dimensions (B, C, H, W)")

    vis_imgs = []
    num_samples = images.size(0)

    for i in range(num_samples):
        # 1. Denormalize
        img = tv_tensors.Image(images[i].cpu())
        if mean is not None and std is not None:
            img = unnormalize_image(img, mean=mean, std=std)

        img_pil = TF.to_pil_image(img)
        img_np = np.array(img_pil)
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        # 2. Convert
        vis_imgs.append(TF.to_tensor(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)))

    if vis_imgs:
        grid = make_grid(vis_imgs, nrow=4)
        tb_logger.add_image(tag, grid, global_step=global_step)
