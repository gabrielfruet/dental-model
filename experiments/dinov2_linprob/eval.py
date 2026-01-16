from pathlib import Path
from typing import Iterable, Optional, cast

import click
import matplotlib
import numpy as np
import rich
import torch
from jaxtyping import Float

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import Tensor
from torch.utils.data import ConcatDataset
from train import collate_typed, create_model, get_data, get_preprocessing_pipeline

from core.handlers.checkpoint import ExperimentMetadata, load_checkpoint
from core.ops.functional.classification import class_probs_to_predicted_labels
from core.types import DatasetSplit, TrainingSample


def extract_metric_from_checkpoint_name(checkpoint_path: Path) -> float:
    # checkpoint is like  state_checkpoint_1_0.8247.pt

    metric_str = checkpoint_path.stem.split("_")[-1]
    return float(metric_str)


def kfold_checkpoint_path_iter(
    kfold_checkpoint_folder: Path,
):
    for fold in sorted(kfold_checkpoint_folder.glob("fold_*")):
        checkpoint_path = max(
            fold.glob("*.pt"),
            key=extract_metric_from_checkpoint_name,
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        yield checkpoint_path


def bootstrap_auc_ci(
    y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 182, seed: int = 42
):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_true_s = y_true[idx]
        y_score_s = y_score[idx]
        # require both classes present to compute AUC
        if np.unique(y_true_s).size < 2:
            continue
        try:
            aucs.append(roc_auc_score(y_true_s, y_score_s))
        except ValueError:
            continue
    if not aucs:
        return None, None, None
    aucs = np.array(aucs)
    mean = float(np.mean(aucs))
    lo = float(np.percentile(aucs, 2.5))
    hi = float(np.percentile(aucs, 97.5))
    return mean, lo, hi


@click.command()
@click.argument("kfold_checkpoint_folder", type=click.Path(exists=True, path_type=Path))
@click.argument("dataset_path", type=click.Path(exists=True, path_type=Path))
def main(kfold_checkpoint_folder: Path, dataset_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model(
        backbone_name="convnext_small",
        num_classes=2,
        device=device,
        dropout=0.0,
    )

    for checkpoint_path in kfold_checkpoint_path_iter(kfold_checkpoint_folder):
        to_load = {
            "model": model,
            "metadata": ExperimentMetadata(),
        }

        load_checkpoint(
            checkpoint_path=checkpoint_path,
            serializables=to_load,
            strict=False,
        )

        mean, std = to_load["metadata"]["mean"], to_load["metadata"]["std"]

        all_dataset = ConcatDataset(
            get_data(
                dataset_path=dataset_path,
                dataset_split=[DatasetSplit.VAL, DatasetSplit.TRAIN],
                preprocessing=get_preprocessing_pipeline(
                    mean=mean,
                    std=std,
                ),
                augmentations=None,
                test_time_augmentations=None,
            )
        )

        val_indices = to_load["metadata"]["val_indices"]

        val_ds = torch.utils.data.Subset(all_dataset, val_indices)
        val_loader = torch.utils.data.DataLoader(
            val_ds,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            collate_fn=collate_typed,
        )

        model.eval()

        with torch.inference_mode():
            y_true_list = []
            y_prob_list = []
            y_pred_list = []

            loader = cast(Iterable[TrainingSample[Tensor, Tensor]], val_loader)

            for sample in loader:
                images = sample.x.to(device)
                labels = sample.target.to(device)
                probs: Float[Tensor, "B 2"] = model.predict(images)
                prediction = class_probs_to_predicted_labels(probs, 2)
                predicted_label = prediction.predicted_cls_id

                y_true_list.append(labels.cpu().numpy().ravel())
                y_prob_list.append(probs[:, 1].cpu().numpy().ravel())
                y_pred_list.append(predicted_label.cpu().numpy().ravel())

            y_true = np.concatenate(y_true_list)
            y_prob = np.concatenate(y_prob_list)
            y_pred = np.concatenate(y_pred_list)

            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            # ROC AUC + bootstrap CI
            auc = roc_auc_score(y_true, y_prob)
            auc_mean, auc_lo, auc_hi = bootstrap_auc_ci(y_true, y_prob, n_boot=182)

            # confusion matrix -> specificity = TN / (TN + FP)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

            rich.print(
                f"Fold {checkpoint_path.parent.name}: "
                f"Accuracy: {acc * 100:.2f}%, "
                f"Precision: {prec:.4f}, "
                f"Sensitivity(Recall): {rec:.4f}, "
                f"F1: {f1:.4f}, "
                f"Specificity: {specificity:.4f}, "
                f"AUC: {auc:.4f}"
                f" AUC bootstrap mean: {auc_mean:.4f}, 95% CI [{auc_lo:.4f}, {auc_hi:.4f}]"
            )

            plots_dir = checkpoint_path.parent / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)

            from sklearn.metrics import auc as _sk_auc
            from sklearn.metrics import precision_recall_curve, roc_curve

            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc_val = float(_sk_auc(fpr, tpr))
            plt.figure()
            plt.plot(fpr, tpr, label=f"AUC = {roc_auc_val:.3f}")
            plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curve - {checkpoint_path.parent.name}")
            plt.legend(loc="lower right")
            roc_path = plots_dir / f"{checkpoint_path.stem}_roc.png"
            plt.savefig(roc_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Saved ROC plot: {roc_path}")

            # now the precision recall
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_auc_val = float(_sk_auc(recall, precision))
            plt.figure()
            plt.plot(recall, precision, label=f"AUC = {pr_auc_val:.3f}")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(f"Precision-Recall Curve - {checkpoint_path.parent.name}")
            plt.legend(loc="lower left")
            pr_path = plots_dir / f"{checkpoint_path.stem}_pr.png"
            plt.savefig(pr_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Saved Precision-Recall plot: {pr_path}")

            # Confusion matrix heatmap
            cm = confusion_matrix(y_true, y_pred)
            plt.figure()
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["neg", "pos"],
                yticklabels=["neg", "pos"],
            )
            plt.ylabel("True label")
            plt.xlabel("Predicted label")
            plt.title(f"Confusion Matrix - {checkpoint_path.parent.name}")
            cm_path = plots_dir / f"{checkpoint_path.stem}_confusion.png"
            plt.savefig(cm_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Saved confusion matrix plot: {cm_path}")


if __name__ == "__main__":
    main()
