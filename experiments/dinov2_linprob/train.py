import datetime as dt
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar, cast

import click
import cv2
import numpy as np
import rich
import torch
import torchvision.transforms.functional as TF
from ignite.engine import Engine, Events
from ignite.handlers import (
    Checkpoint,
    CosineAnnealingScheduler,
    ModelCheckpoint,
    TensorboardLogger,
    global_step_from_engine,
)
from ignite.handlers.tensorboard_logger import OutputHandler
from ignite.metrics import ClassificationReport, RunningAverage
from torch import Tensor, nn
from torch.optim.optimizer import Optimizer
from torch.utils.data import DataLoader
from torchvision import tv_tensors
from torchvision.datasets import ImageFolder
from torchvision.models import get_model
from torchvision.transforms import v2
from typing_extensions import Self

from core.datasets.wrappers.classification import (
    ImageClassificationSample,
    TypedDatasetFolderWrapper,
)
from core.domain.classification import ClassLogits, Label
from core.log import setup_logging
from core.models.backbones import Backbone
from core.models.classification.linear import LinearClassificationModel, LinearHead
from core.models.losses.classification import BCELoss
from core.models.pool import GlobalAveragePool
from core.tv_tensors.dispatchers import smart_stack
from core.types.data import ClassMapping, DatasetSplit, TrainingSample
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
        return (2,)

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
    def spatial_dims(self) -> tuple[int, ...] | None:
        return None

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
    images = smart_stack([sample.images for sample in batch])
    labels = smart_stack([sample.labels for sample in batch])

    return TrainingSample(x=images, target=labels)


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


def unnormalize_image(
    image: tv_tensors.Image,
    mean: list[float] | torch.Tensor | None,
    std: list[float] | torch.Tensor | None,
) -> tv_tensors.Image:
    """Unnormalize a TV Tensor image given mean and std."""
    mean = [0.0, 0.0, 0.0] if mean is None else mean
    std = [1.0, 1.0, 1.0] if std is None else std
    img = image * torch.tensor(std).view(3, 1, 1)
    img = img + torch.tensor(mean).view(3, 1, 1)
    img = img.clamp(0, 1)
    return tv_tensors.Image(img)


def create_classification_image_logger(
    model: LinearClassificationModel,
    device: torch.device,
    val_batch: TrainingSample[tv_tensors.Image, Label],
    trainer: Engine,
    logger: TensorboardLogger,
    class_mapping: ClassMapping,
    max_images: int = 16,
    mean: list[float] | torch.Tensor | None = None,
    std: list[float] | torch.Tensor | None = None,
) -> Callable[[Engine], None]:
    def _log_images(
        engine: Engine,
    ):
        model.eval()
        with torch.no_grad():
            images = cast(tv_tensors.Image, val_batch.x.to(device))
            labels = cast(Label, val_batch.target.to(device))
            probs = model.predict(images)
            pred_probs, predicted = probs.to_predicted_labels()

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
    mean: list[float] | torch.Tensor | None = None,
    std: list[float] | torch.Tensor | None = None,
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


def setup_tblogger(
    trainer: Engine,
    optimizer: Optimizer,
    logdir: str,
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

    logger.attach(
        trainer,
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

    return logger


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


def setup_checkpointing(
    trainer: Engine,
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
        global_step_transform=global_step_from_engine(trainer),
    )

    trainer.add_event_handler(
        event,
        checkpoint_handler,
        serializables,
    )


def compute_image_seq_mean_std(
    dataloader: Iterable[tv_tensors.Image],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the mean and standard deviation of images in a dataloader.

    Assume images are batched
    Assume images are in (B, C, H, W) format
    """
    running_mean = torch.zeros(3)
    running_m2 = torch.zeros(3)
    total_n = 0

    for images in dataloader:
        batch_n = images.size(0) * images.size(2) * images.size(3)  # B * H * W
        batch_pixels = images.permute(1, 0, 2, 3).reshape(3, -1)  # C x (B*H*W)

        batch_mean = batch_pixels.mean(dim=1)
        batch_m2 = ((batch_pixels - batch_mean[:, None]) ** 2).sum(dim=1)

        if total_n == 0:
            running_mean = batch_mean
            running_m2 = batch_m2
            total_n = batch_n
        else:
            total_n += batch_n
            delta = batch_mean - running_mean

            running_mean = running_mean + delta * (batch_n / total_n)
            running_m2 = (
                running_m2
                + batch_m2
                + (delta**2) * ((total_n - batch_n) * batch_n / total_n)
            )

    variance = running_m2 / (total_n - 1)
    std = variance.sqrt()

    return running_mean, std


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


def create_model(
    backbone_name: str, class_mapping: ClassMapping, device: torch.device
) -> LinearClassificationModel:
    if backbone_name == "dinov2":
        backbone = dinov2_backbone()
    else:
        backbone = tv_feature_extractor(backbone_name)

    backbone.requires_grad_(False)

    head = LinearHead(
        input_dim=backbone.num_out_channels,
        dropout=0.5,
        num_classes=len(class_mapping),
    )

    if backbone.spatial_dims is None:
        pooler = nn.Identity()
    else:
        pooler = GlobalAveragePool(dims=backbone.spatial_dims)

    model = LinearClassificationModel(
        backbone=backbone,
        head=head,
        num_classes=len(class_mapping),
        pooler=pooler,
        loss=BCELoss(),
    )

    model = model.to(device)

    return model


def get_data(
    dataset_path: Path,
    dataset_split: list[DatasetSplit],
    preprocessing: Callable | None,
    augmentations: Callable | None,
) -> tuple[TypedDatasetFolderWrapper, ...]:
    if not dataset_split:
        raise ValueError("dataset_split must contain at least one split")

    augmentations = augmentations or v2.Identity()
    preprocessing = preprocessing or v2.Identity()

    data_list = []

    for split in dataset_split:
        if split == DatasetSplit.TRAIN:
            raw_ds = ImageFolder(
                root=dataset_path / "train",
                transform=v2.Compose([preprocessing, augmentations]),
            )
            data_list.append(TypedDatasetFolderWrapper(raw_ds))

        elif split == DatasetSplit.VAL:
            raw_ds = ImageFolder(
                root=dataset_path / "val",
                transform=v2.Compose([preprocessing]),
            )
            data_list.append(TypedDatasetFolderWrapper(raw_ds))
        else:
            raise ValueError(f"Unsupported dataset split: {split}")

    return tuple(data_list)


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
    "--ckpt-path",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to model checkpoint to load",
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
    ckpt_path: Path | None,
    unfreeze_backbone_epoch: int | None,
):
    rich.print("[bold green]Training started...[/bold green]")
    logdir = f"checkpoints/dental_model/{dt.datetime.now():%Y%m%d_%H%M%S}"

    # 1. Setup Data
    (train_ds_for_stats,) = get_data(
        dataset_path=dataset_path,
        dataset_split=[DatasetSplit.TRAIN],
        preprocessing=v2.Compose([v2.Resize((224, 224)), v2.ToTensor()]),
        augmentations=None,
    )

    train_dl_for_stats = DataLoader(
        train_ds_for_stats,
        batch_size=batch_size,
        collate_fn=collate_typed,
        shuffle=False,
        num_workers=0,
    )

    mean, std = compute_image_seq_mean_std(
        map(lambda sample: cast(tv_tensors.Image, sample.x), train_dl_for_stats)
    )

    rich.print(f"Computed Dataset Mean: {mean.tolist()}")
    rich.print(f"Computed Dataset Std: {std.tolist()}")

    augmentations = [
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(degrees=15.0),
    ]
    data_transforms = [
        v2.Resize((224, 224)),
        v2.ToTensor(),
        v2.Normalize(mean=mean.tolist(), std=std.tolist()),
    ]

    train_ds, val_ds = get_data(
        dataset_path=dataset_path,
        dataset_split=[DatasetSplit.TRAIN, DatasetSplit.VAL],
        preprocessing=v2.Compose(data_transforms),
        augmentations=v2.Compose(augmentations),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_typed,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_typed,
    )

    model = create_model(
        backbone_name="dinov2",
        class_mapping=train_ds.class_mapping,
        device=device,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    trainer = Engine(create_generic_train_step(model, optimizer, device))
    evaluator = Engine(create_generic_evaluation_step(model, device, compute_loss=True))

    logger = setup_tblogger(trainer, optimizer, logdir)

    fixed_train_batch = next(iter(train_loader))

    log_images_batches(
        tb_logger=logger,
        images=cast(tv_tensors.Image, fixed_train_batch.x),
        tag="train/fixed_batch",
        global_step=0,
        mean=mean,
        std=std,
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
            mean=mean,
            std=std,
        ),
    )

    scheduler = CosineAnnealingScheduler(
        optimizer, "lr", start_value=lr, end_value=1e-6, cycle_size=epochs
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
            unfreeze_module_at(model.backbone),
        )

    @trainer.on(Events.EPOCH_COMPLETED)
    def run_validation(engine: Engine):
        evaluator.run(val_loader)
        engine.state.metrics = evaluator.state.metrics

        rich.print(
            f"Epoch [{engine.state.epoch}/{epochs}] Train Loss: {engine.state.output:.4f} | Val Loss: {evaluator.state.metrics['loss']:.4f}"
        )
        assert engine.state.epoch_length is not None
        assert engine.state.times is not None
        assert "EPOCH_COMPLETED" in engine.state.times

        rich.print(
            f"Speed: {engine.state.epoch_length / engine.state.times['EPOCH_COMPLETED']:.2f} it/sec"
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

    persisted_by_checkpoint = {
        "model": model,
        "optimizer": optimizer,
        "trainer": trainer,
    }

    load_checkpoint(
        checkpoint_path=ckpt_path,
        serializables=persisted_by_checkpoint,
    )

    setup_checkpointing(
        trainer=trainer,
        serializables=persisted_by_checkpoint,
        dirname=logdir,
        filename_prefix="state",
        score_function=lambda eng: eng.state.metrics["macro avg"]["f1-score"],
        n_saved=3,
    )

    # trainer.add_event_handler(
    #     event_name=Events.EPOCH_COMPLETED(after=unfreeze_backbone_epoch or 0),
    #     handler=EarlyStopping(
    #         patience=20,
    #         score_function=lambda eng: eng.state.metrics["macro avg"]["f1-score"],
    #         trainer=trainer,
    #     ),
    # )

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
            gt_label = train_ds.class_mapping.index_to_class[labels[i].item()]
            pred_label = train_ds.class_mapping.index_to_class[predicted[i].item()]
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


if __name__ == "__main__":
    train()
