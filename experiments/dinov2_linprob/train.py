import datetime as dt
import gc
import os
from pathlib import Path
from typing import Any, Callable, cast, dataclass_transform

import click
import numpy as np
import rich
import torch
from ignite.engine import Engine, Events
from ignite.handlers import (
    ConcatScheduler,
    CosineAnnealingScheduler,
    ParamScheduler,
    ProgressBar,
)
from ignite.metrics import (
    ROC_AUC,
    GpuInfo,
    RunningAverage,
)
from jaxtyping import Float
from sklearn.model_selection import KFold
from torch import Tensor, nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import tv_tensors
from torchvision.datasets import ImageFolder
from torchvision.models import get_model
from torchvision.transforms import v2
from typing_extensions import Self

from core.datasets.wrappers.classification import (
    ImageClassificationSample,
    TypedDatasetFolderWrapper,
)
from core.engine import create_generic_evaluation_step, create_generic_train_step
from core.handlers import setup_tblogger
from core.handlers.checkpoint import (
    ExperimentMetadata,
    checkpoint_saver,
    load_checkpoint,
)
from core.helpers.image import compute_running_image_seq_mean_std
from core.log import EpochSummaryLogger, setup_logging
from core.log.image import create_classification_image_logger, log_images_batches
from core.log.module import model_summary
from core.metrics import ClassificationReport
from core.models.classification.linear import LinearClassificationModel, LinearHead
from core.models.losses.classification import BCELoss, SigmoidFocalLoss
from core.models.pool import GlobalAveragePool
from core.ops.functional.classification import (
    logits_to_class_probs,
    select_probs_by_labels,
)
from core.tv_tensors.dispatchers import smart_stack
from core.types.data import ClassMapping, DatasetSplit, TrainingSample

setup_logging(ignore_modules=["tqdm", "PIL", "torchvision", "ignite"])
torch.random.manual_seed(42)


class DINOv2FeatureAdapter(nn.Module):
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

    def extract_canonical_features(
        self, x: Float[Tensor, "B C H W"]
    ) -> Float[Tensor, "B N C"]:
        features = self(x)
        cls_tokens = features["x_norm_patchtokens"]
        cls_tokens = cls_tokens.permute(0, 2, 1)  # B C N -> B N C for pooling
        return cls_tokens

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        features = self.dinov2_model.forward_features(x)
        return features


class TorchVisionBackboneAdapter(nn.Module):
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


class ResNetFeatureAdapter(nn.Module):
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

    def extract_canonical_features(
        self, x: Float[Tensor, "B C H W"]
    ) -> Float[Tensor, "B O Ho Wo"]:
        features = self(x)
        feat_map = features[-1]  # Use the output of layer4
        return feat_map

    def forward(
        self, x: Float[Tensor, "B C H W"]
    ) -> list[Float[Tensor, "B ?O ?Ho ?Wo"]]:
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

    output_dim = None
    if hasattr(model, "fc"):
        model.fc = nn.Identity()
        output_dim = cast(nn.Linear, model.fc).in_features

    if hasattr(model, "classifier"):
        model.classifier = nn.Identity()
        dummy_image = torch.randn(1, 3, 224, 224)
        with torch.inference_mode():
            dummy_output = model(dummy_image)

        output_dim = dummy_output.shape[1]

    if output_dim is None:
        raise ValueError("Could not determine output dimension of the model")

    rich.print(f"Loaded TV backbone '{name}' with output dim {output_dim}")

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


def create_model(
    backbone_name: str,
    num_classes: int,
    device: torch.device,
    dropout: float,
) -> LinearClassificationModel:
    if backbone_name == "dinov2":
        backbone = dinov2_backbone()
    else:
        backbone = tv_feature_extractor(backbone_name)

    backbone.requires_grad_(False)

    head = LinearHead(
        input_dim=backbone.num_out_channels,
        dropout=dropout,
        num_classes=num_classes,
        norm_layer=lambda: nn.LayerNorm(backbone.num_out_channels),
    )

    if backbone.spatial_dims is None:
        pooler = nn.Identity()
    else:
        pooler = GlobalAveragePool(dims=backbone.spatial_dims)

    model = LinearClassificationModel(
        backbone=backbone,
        head=head,
        pooler=pooler,
        loss=SigmoidFocalLoss(),
        num_classes=num_classes,
    )

    model = model.to(device)

    return model


def get_data(
    dataset_path: Path,
    dataset_split: list[DatasetSplit],
    preprocessing: Callable | None,
    augmentations: Callable | None,
    test_time_augmentations: Callable | None = None,
) -> tuple[TypedDatasetFolderWrapper, ...]:
    if not dataset_split:
        raise ValueError("dataset_split must contain at least one split")

    augmentations = augmentations or v2.Identity()
    preprocessing = preprocessing or v2.Identity()
    test_time_augmentations = test_time_augmentations or v2.Identity()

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
                transform=v2.Compose([preprocessing, test_time_augmentations]),
            )
            data_list.append(TypedDatasetFolderWrapper(raw_ds))
        else:
            raise ValueError(f"Unsupported dataset split: {split}")

    return tuple(data_list)


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    lr: float,
    epochs: int,
    unfreeze_backbone_epoch: int | None,
    unfreeze_scale: float = 0.111,
) -> ParamScheduler:
    if unfreeze_backbone_epoch is None:
        scheduler = CosineAnnealingScheduler(
            optimizer, "lr", start_value=lr, end_value=1e-6, cycle_size=epochs
        )
    else:
        first_cycle_duration = unfreeze_backbone_epoch or 0
        second_cycle_duration = max(epochs - first_cycle_duration, 1)

        scheduler = ConcatScheduler(
            [
                CosineAnnealingScheduler(
                    optimizer,
                    "lr",
                    start_value=lr,
                    end_value=1e-6,
                    cycle_size=first_cycle_duration,
                ),
                CosineAnnealingScheduler(
                    optimizer,
                    "lr",
                    start_value=lr * unfreeze_scale,
                    end_value=1e-6 * unfreeze_scale,
                    cycle_size=second_cycle_duration,
                ),
            ],
            durations=[first_cycle_duration],
        )

    return scheduler


def configure_experiment(
    trainer: Engine,
    evaluator: Engine,
    val_loader: DataLoader,
    scheduler: ParamScheduler,
):
    trainer.add_event_handler(Events.EPOCH_STARTED, scheduler)

    @trainer.on(Events.EPOCH_COMPLETED)
    def run_validation(engine: Engine):
        evaluator.run(val_loader)

    GpuInfo().attach(trainer)
    RunningAverage(output_transform=lambda x: x["loss"]).attach(trainer, "loss")
    RunningAverage(output_transform=lambda x: x["loss"]).attach(evaluator, "loss")


def setup_visual_logging(
    trainer: Engine,
    evaluator: Engine,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model: LinearClassificationModel,
    device: torch.device,
    logger: Any,
    class_mapping: ClassMapping,
    mean: Tensor,
    std: Tensor,
):
    fixed_train_batch = next(iter(train_loader))

    log_images_batches(
        tb_logger=logger,
        images=cast(tv_tensors.Image, fixed_train_batch.x),
        tag="train/fixed_batch",
        global_step=0,
        mean=mean,
        std=std,
    )

    fixed_val_batch = next(iter(val_loader))

    evaluator.add_event_handler(
        Events.EPOCH_COMPLETED,
        create_classification_image_logger(
            model,
            device,
            fixed_val_batch,
            trainer,
            logger,
            class_mapping=class_mapping,
            max_images=16,
            mean=mean,
            std=std,
        ),
    )


def setup_metrics(evaluator: Engine, class_mapping: ClassMapping):
    roc_auc = ROC_AUC(
        output_transform=lambda x: (
            select_probs_by_labels(
                logits_to_class_probs(x["output"], num_classes=len(class_mapping)),
                labels=x["target"],
            ),
            x["target"],
        ),
    )
    classification_report = ClassificationReport(
        output_transform=lambda x: (
            logits_to_class_probs(x["output"], num_classes=len(class_mapping)),
            x["target"],
        ),
        output_dict=True,
        is_multilabel=False,
        labels=class_mapping.index_to_class,
    )

    roc_auc.attach(evaluator, "roc_auc")
    classification_report.attach(evaluator, "classification_report")


def setup_backbone_unfreezing(
    trainer: Engine,
    model: LinearClassificationModel,
    unfreeze_backbone_epoch: int | None,
):
    if unfreeze_backbone_epoch is not None:
        trainer.add_event_handler(
            Events.EPOCH_STARTED(once=unfreeze_backbone_epoch),
            unfreeze_module_at(model.backbone),
        )


def get_preprocessing_pipeline(mean: list[float], std: list[float]) -> v2.Compose:
    return v2.Compose(
        [
            v2.Resize((224, 224)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ]
    )


def setup_cli(trainer: Engine, evaluator: Engine, epochs: int):
    ProgressBar(persist=True).attach(trainer, metric_names="all")
    EpochSummaryLogger(epochs).attach(
        evaluator,
        metric_names="all",
        exclude_metric_names=["classification_report"],
        event_name=Events.EPOCH_COMPLETED,
    )


@click.command()
@click.argument("experiment_name", type=str)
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
@click.option(
    "--num-workers",
    default=os.cpu_count(),
    type=int,
    help="Number of workers for data loading",
)
def train(
    experiment_name: str,
    dataset_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    num_workers: int,
    ckpt_path: Path | None,
    unfreeze_backbone_epoch: int | None,
):
    rich.print("[bold green]Training started...[/bold green]")

    (train_ds_for_stats,) = get_data(
        dataset_path=dataset_path,
        dataset_split=[DatasetSplit.TRAIN],
        preprocessing=v2.Compose(
            [
                v2.Resize(
                    (224, 224),
                ),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ]
        ),
        augmentations=None,
    )

    train_dl_for_stats = DataLoader(
        train_ds_for_stats,
        batch_size=batch_size,
        collate_fn=collate_typed,
        shuffle=False,
        num_workers=0,
    )

    mean, std = compute_running_image_seq_mean_std(
        map(lambda sample: sample.x, train_dl_for_stats)
    )

    rich.print(f"Computed Dataset Mean: {mean.tolist()}")
    rich.print(f"Computed Dataset Std: {std.tolist()}")

    augmentations = [
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(degrees=15.0),
    ]
    data_transforms = get_preprocessing_pipeline(mean=mean.tolist(), std=std.tolist())
    class_mapping = train_ds_for_stats.class_mapping

    train_ds_original_view = ConcatDataset(
        get_data(
            dataset_path=dataset_path,
            dataset_split=[DatasetSplit.TRAIN, DatasetSplit.VAL],
            preprocessing=data_transforms,
            augmentations=v2.Compose(augmentations),
            test_time_augmentations=v2.Compose(augmentations),
        )
    )

    val_ds_original_view = ConcatDataset(
        get_data(
            dataset_path=dataset_path,
            dataset_split=[DatasetSplit.TRAIN, DatasetSplit.VAL],
            preprocessing=data_transforms,
            augmentations=None,
            test_time_augmentations=None,
        )
    )

    base_logdir = f"checkpoints/{experiment_name}/{dt.datetime.now():%Y%m%d_%H%M%S}"

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(
        kf.split(np.arange(len(train_ds_original_view)))
    ):
        rich.print(f"[bold blue]Starting Fold {fold + 1}[/bold blue]")
        logdir = f"{base_logdir}/fold_{fold + 1}"
        train_ds = torch.utils.data.Subset(train_ds_original_view, train_idx.tolist())
        val_ds = torch.utils.data.Subset(val_ds_original_view, val_idx.tolist())

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_typed,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_typed,
        )

        model = create_model(
            backbone_name="convnext_small",
            num_classes=len(class_mapping),
            device=device,
            dropout=0.4,
        )
        model_summary(model, maxdepth=2)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
        scheduler = get_scheduler(
            optimizer=optimizer,
            lr=lr,
            epochs=epochs,
            unfreeze_backbone_epoch=unfreeze_backbone_epoch,
        )

        trainer = Engine(create_generic_train_step(model, optimizer, device))
        evaluator = Engine(
            create_generic_evaluation_step(model, device, compute_loss=True)
        )
        configure_experiment(
            trainer, evaluator, val_loader=val_loader, scheduler=scheduler
        )

        logger = setup_tblogger(
            trainer,
            evaluator,
            logdir,
            model,
            optimizer,
            scheduler,
        )

        setup_visual_logging(
            trainer,
            evaluator,
            train_loader,
            val_loader,
            model,
            device,
            logger,
            class_mapping,
            mean,
            std,
        )

        setup_metrics(evaluator, class_mapping=class_mapping)

        setup_backbone_unfreezing(
            trainer,
            model,
            unfreeze_backbone_epoch=unfreeze_backbone_epoch,
        )

        persisted_by_checkpoint = {
            "model": model,
            "optimizer": optimizer,
            "trainer": trainer,
            "metadata": ExperimentMetadata(
                mean=mean.tolist(),
                std=std.tolist(),
                train_indices=train_idx.tolist(),
                val_indices=val_idx.tolist(),
            ),
        }

        load_checkpoint(
            checkpoint_path=ckpt_path,
            serializables=persisted_by_checkpoint,
        )

        checkpoint_saver(
            engine=evaluator,
            serializables=persisted_by_checkpoint,
            dirname=logdir,
            filename_prefix="state",
            score_function=lambda eng: eng.state.metrics["macro avg"]["f1-score"],
            n_saved=3,
        )

        setup_cli(trainer, evaluator, epochs=epochs)

        trainer.run(train_loader, max_epochs=epochs)

        model.to("cpu")

        del (
            model,
            optimizer,
            trainer,
            evaluator,
            logger,
            scheduler,
            train_loader,
            val_loader,
        )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


if __name__ == "__main__":
    train()
