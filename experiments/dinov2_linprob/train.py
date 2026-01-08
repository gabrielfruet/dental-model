from pathlib import Path
from typing import Any, Callable, cast

import click
import cv2
import numpy as np
import rich
import torch
from ignite.engine import Engine, Events
from ignite.handlers import (
    CosineAnnealingScheduler,
    LinearCyclicalScheduler,
    TensorboardLogger,
    global_step_from_engine,
)
from ignite.handlers.tensorboard_logger import OutputHandler
from ignite.metrics import ClassificationReport, RunningAverage
from torch import Tensor, nn
from torch.optim.optimizer import Optimizer
from torchvision import tv_tensors
from torchvision.models import get_model
from torchvision.models.feature_extraction import create_feature_extractor
from typing_extensions import Self

from core.datasets.wrappers.classification import (
    ImageClassificationSample,
    TypedDatasetFolder,
)
from core.domain.classification import ClassLogits, Label
from core.log import setup_logging
from core.models.backbones import Backbone, FeatureProvider
from core.models.classification.linear import LinearClassificationModel, LinearHead
from core.models.losses.classification import BCELoss
from core.models.pool import GlobalAveragePool
from core.types.data import ClassMapping, TrainingSample
from core.types.model import Model

setup_logging(ignore_modules=["tqdm", "PIL", "torchvision", "ignite"])
torch.random.manual_seed(42)


class DINOv2FeatureAdapter(Backbone[Tensor, dict[str, Tensor]]):
    def __init__(self, dinov2_model: nn.Module):
        super().__init__()
        self.dinov2_model: Any = dinov2_model

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.dinov2_model.train(mode)
        return self

    @property
    def spatial_dims(self) -> tuple[int, ...] | None:
        return None

    @property
    def num_out_channels(self) -> int:
        return 768

    @property
    def num_in_channels(self) -> int:
        return 3

    def extract_canonical_features(self, x: Tensor) -> Tensor:
        features = self(x)
        cls_tokens = features["x_norm_patchtokens"]
        cls_tokens = cls_tokens.permute(0, 2, 1)  # B C N -> B N C for pooling
        return cls_tokens

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        features = self.dinov2_model.forward_features(x)
        return features


class TorchVisionBackboneAdapter(Backbone[Tensor, Tensor]):
    def __init__(self, tv_backbone: nn.Module, output_dim: int):
        super().__init__()
        self.tv_backbone: Any = tv_backbone
        self.output_dim = output_dim

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.tv_backbone.train(mode)
        return self

    @property
    def spatial_dims(self) -> tuple[int, ...]:
        return (2, 3)

    @property
    def num_out_channels(self) -> int:
        return self.output_dim

    @property
    def num_in_channels(self) -> int:
        return 3

    def extract_canonical_features(self, x: Tensor) -> Tensor:
        features = self(x)
        return features

    def forward(self, x: Tensor) -> Tensor:
        return self.tv_backbone(x)


class ResNetFeatureAdapter(Backbone[Tensor, list[Tensor]]):
    def __init__(self, resnet_model: nn.Module):
        super().__init__()
        self.resnet_model: Any = resnet_model

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.resnet_model.train(mode)
        return self

    @property
    def spatial_dims(self) -> tuple[int, ...]:
        return (2, 3)

    @property
    def num_out_channels(self) -> int:
        return 2048

    @property
    def num_in_channels(self) -> int:
        return 3

    def extract_canonical_features(self, x: Tensor) -> Tensor:
        features = self(x)
        feat_map = features[-1]  # Use the output of layer4
        return feat_map

    def forward(self, x: Tensor) -> list[Tensor]:
        return self.resnet_model(x)


def dinov2_backbone() -> DINOv2FeatureAdapter:
    rich.print("Loading DINOv2 backbone...")
    backbone_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    if not isinstance(backbone_model, nn.Module):
        raise TypeError("Backbone is not an nn.Module")

    backbone_model = cast(Any, backbone_model)

    # Freeze backbone
    backbone_model.requires_grad_(False)

    backbone = DINOv2FeatureAdapter(dinov2_model=backbone_model)
    return backbone


def tv_feature_extractor(name: str) -> TorchVisionBackboneAdapter:
    model = get_model(name, pretrained=True)

    if not hasattr(model, "fc"):
        raise ValueError(f"Model {name} does not have attribute 'fc' to remove")

    output_dim = cast(nn.Linear, model.fc).in_features

    model.fc = nn.Identity()

    return TorchVisionBackboneAdapter(tv_backbone=model, output_dim=output_dim)


def collate_typed(batch: list[ImageClassificationSample]) -> TrainingSample:
    return torch.stack(batch).to_training_sample()  # type: ignore


def unfreeze_module_at(module: nn.Module) -> Callable:
    def _unfreeze(engine: Engine):
        module.requires_grad_(True)
        rich.print(f"Unfroze module {module._get_name()}")

    return _unfreeze


StepType = Callable[[Engine, TrainingSample], Any]


def create_generic_train_step(
    model: Model, optimizer: Optimizer, device: torch.device
) -> StepType:
    def _step(engine: Engine, batch: TrainingSample) -> float:
        model.train()
        images = batch.x.to(device)
        labels = batch.target.to(device)

        optimizer.zero_grad()
        loss = model.training_step(images, target=labels)

        if isinstance(loss, torch.Tensor):
            loss.backward()
            optimizer.step()
            return loss.item()

        return loss

    return _step


def create_generic_evaluation_step(
    model: Model, device: torch.device, compute_loss: bool = True
) -> StepType:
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
                encoded_target = model.encoder(labels)
                loss = model.loss(output, encoded_target)
                result["loss"] = loss

        return result

    return _step


def create_classification_image_logger(
    model: LinearClassificationModel,
    device: torch.device,
    val_batch: TrainingSample[tv_tensors.Image, Label],
    trainer: Engine,
    logger: TensorboardLogger,
    class_mapping: ClassMapping,
    max_images: int = 16,
) -> Callable[[Engine], None]:
    def _log_images(
        engine: Engine,
    ):
        model.eval()
        with torch.no_grad():
            images = cast(tv_tensors.Image, val_batch.x.to(device))
            labels = cast(Label, val_batch.target.to(device))
            breakpoint()
            probs = model.predict(images)
            pred_probs, predicted = probs.to_predicted_labels()

        from torchvision.utils import make_grid

        vis_imgs = []
        num_samples = min(max_images, images.size(0))

        for i in range(num_samples):
            # 1. Denormalize
            img = images[i].cpu()
            img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img = img + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            img = img.clamp(0, 1)

            # 2. Convert to numpy for drawing
            img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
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
            vis_imgs.append(
                torch.from_numpy(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)).permute(
                    2, 0, 1
                )
            )

        if vis_imgs:
            grid = make_grid(vis_imgs, nrow=4)
            logger.add_image("val/predictions", grid, global_step=trainer.state.epoch)

    return _log_images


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


def flatten_metrics(
    metrics: dict[str, Any], parent_key: str = "", sep: str = "/"
) -> dict[str, Any]:
    items = []
    for k, v in metrics.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_metrics(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


@click.command()
@click.argument(
    "dataset_path", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option("--epochs", default=10, help="Number of epochs")
@click.option("--batch-size", default=32, help="Batch size")
@click.option("--lr", default=1e-3, help="Learning rate")
@click.option(
    "--device",
    default=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
    type=torch.device,
)
@click.option(
    "--unfreeze-backbone-epoch",
    default=None,
    type=int,
    help="Epoch to unfreeze the backbone",
)
def train(
    dataset_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    unfreeze_backbone_epoch: int | None,
):
    rich.print("[bold green]Training started...[/bold green]")

    from torch.utils.data import DataLoader
    from torchvision import transforms
    from torchvision.datasets import ImageFolder

    # 1. Setup Data
    augmentations = [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomGrayscale(p=0.3),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
    ]
    data_transforms = [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    train_ds_raw = ImageFolder(
        root=dataset_path / "train",
        transform=transforms.Compose([*data_transforms, *augmentations]),
    )
    val_ds_raw = ImageFolder(
        root=dataset_path / "val", transform=transforms.Compose([*data_transforms])
    )

    train_ds = TypedDatasetFolder(train_ds_raw)
    val_ds = TypedDatasetFolder(val_ds_raw)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_typed,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_typed,
    )

    rich.print(f"Classes: {train_ds_raw.classes}")
    num_classes = len(train_ds_raw.classes)

    backbone = tv_feature_extractor("resnet50")
    backbone.requires_grad_(False)

    head = LinearHead(
        input_dim=backbone.num_out_channels,
        dropout=0.5,
        num_classes=num_classes,
        layer_norm=True,
    )

    # pooler = GlobalAveragePool(dims=backbone.spatial_dims)
    pooler = nn.Identity()

    model = LinearClassificationModel(
        backbone=backbone,
        head=head,
        num_classes=num_classes,
        pooler=pooler,
        loss=BCELoss(),
    )

    model = model.to(device)

    optimizer = torch.optim.Adam(model.head.parameters(), lr=lr)

    # model: LinearClassificationModel = cast(
    #     LinearClassificationModel, torch.compile(model)
    # )

    train_step = create_generic_train_step(model, optimizer, device)
    val_step = create_generic_evaluation_step(model, device, compute_loss=True)

    trainer = Engine(train_step)
    evaluator = Engine(val_step)

    logger = TensorboardLogger()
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

    # Fetch a fixed batch for visualization
    fixed_val_batch = next(iter(val_loader))

    evaluator.add_event_handler(
        Events.EPOCH_COMPLETED,
        create_classification_image_logger(
            model,
            device,
            fixed_val_batch,
            trainer,
            logger,
            class_mapping=train_ds.class_mapping,
            max_images=16,
        ),
    )

    logger.attach(
        evaluator,
        log_handler=OutputHandler(
            tag="val",
            metric_names="all",
            global_step_transform=global_step_from_engine(trainer),
        ),
        event_name=Events.EPOCH_COMPLETED,
    )

    logger.attach_opt_params_handler(
        trainer, event_name=Events.EPOCH_STARTED, optimizer=optimizer, param_name="lr"
    )

    scheduler = CosineAnnealingScheduler(
        optimizer,
        "lr",
        start_value=lr,
        end_value=1e-6,
        cycle_size=epochs,
        # warmup_duration=10,
    )
    trainer.add_event_handler(Events.EPOCH_STARTED, scheduler)

    RunningAverage(output_transform=lambda x: x).attach(trainer, "loss")
    RunningAverage(output_transform=lambda x: x["loss"]).attach(evaluator, "loss")

    ClassificationReport(
        output_transform=lambda x: (
            cast(ClassLogits, x["output"]).to_class_probs(),
            x["target"],
        ),
        output_dict=True,
        is_multilabel=False,
        labels=train_ds.class_mapping.index_to_class,
    ).attach(evaluator, "cr")

    if unfreeze_backbone_epoch is not None:
        trainer.add_event_handler(
            Events.EPOCH_STARTED(once=unfreeze_backbone_epoch),
            unfreeze_module_at(backbone),
        )

        @trainer.on(Events.EPOCH_STARTED(once=unfreeze_backbone_epoch + 1))
        def log_model_summary(engine):
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            total_params = sum(p.numel() for p in model.parameters())

            print(f"Total Parameters: {total_params:,}")
            print(f"Trainable Parameters: {trainable_params:,}")

    @trainer.on(Events.EPOCH_COMPLETED)
    def run_validation(engine: Engine):
        evaluator.run(val_loader)

        rich.print(
            f"Epoch [{engine.state.epoch}/{epochs}] Train Loss: {engine.state.metrics['loss']:.4f}"
        )

        rich.print("Classification Report:")
        cr_dict = evaluator.state.metrics["cr"]
        for class_name, metrics in cr_dict.items():
            precision = metrics["precision"]
            recall = metrics["recall"]
            f1_score = metrics["f1-score"]
            rich.print(
                f" Class: {class_name:<10} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1_score:.4f}"
            )

    @trainer.on(Events.EPOCH_STARTED)
    def log_lr(engine: Engine):
        lr = optimizer.param_groups[0]["lr"]
        rich.print(f"Epoch {engine.state.epoch} starting with learning rate: {lr:.6f}")

    trainer.run(train_loader, max_epochs=epochs)

    # show some predictions and their gt
    from torchvision.utils import make_grid

    model.eval()
    with torch.no_grad():
        batch = next(iter(val_loader))
        images = batch.x.to(device)
        labels = batch.target.to(device)

        probs = model.predict(images)
        pred_probs, predicted = probs.max(1)

        vis_imgs = []
        num_samples = min(16, images.size(0))  # Show up to 16 images

        for i in range(num_samples):
            # 1. Denormalize
            img = images[i].cpu()
            img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img = img + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            img = img.clamp(0, 1)

            # 2. Convert to numpy for drawing
            img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            # 3. Prepare Text
            gt_label = train_ds_raw.classes[labels[i].item()]
            pred_label = train_ds_raw.classes[predicted[i].item()]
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

            # 5. Convert back to tensor for make_grid
            vis_imgs.append(
                torch.from_numpy(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)).permute(
                    2, 0, 1
                )
            )

        # 6. Create Grid
        grid = make_grid(vis_imgs, nrow=4, padding=4, pad_value=255)
        grid_np = grid.permute(1, 2, 0).numpy()
        grid_np = cv2.cvtColor(grid_np, cv2.COLOR_RGB2BGR)

        cv2.imshow("Validation Batch Grid", grid_np)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Save model
    torch.save(model.state_dict(), "dinov2_classifier.pth")
    rich.print("Model saved to dinov2_classifier.pth")


if __name__ == "__main__":
    train()
