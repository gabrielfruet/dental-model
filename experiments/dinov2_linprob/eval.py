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

plt.style.use("seaborn-v0_8-dark")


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


def decision_curve_analysis(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: Optional[np.ndarray] = None
):
    """
    Compute Decision Curve Analysis (DCA) net benefits.

    Returns:
        thresholds: Array of threshold probabilities
        net_benefit_model: Net benefit for the model
        net_benefit_treat_all: Net benefit for treat-all strategy
        net_benefit_treat_none: Net benefit for treat-none strategy (always 0)
    """
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    n = len(y_true)
    prevalence = np.mean(y_true)

    net_benefit_model = []
    net_benefit_treat_all = []
    net_benefit_treat_none = []

    for threshold in thresholds:
        # Predict positive if probability >= threshold
        y_pred = (y_prob >= threshold).astype(int)

        # Calculate TP and FP
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))

        # Net benefit for model
        if threshold < 1.0:
            nb_model = (tp / n) - (fp / n) * (threshold / (1 - threshold))
        else:
            nb_model = 0
        net_benefit_model.append(nb_model)

        # Net benefit for treat all
        if threshold < 1.0:
            nb_treat_all = prevalence - (1 - prevalence) * (threshold / (1 - threshold))
        else:
            nb_treat_all = 0
        net_benefit_treat_all.append(nb_treat_all)

        # Net benefit for treat none (always 0)
        net_benefit_treat_none.append(0.0)

    return (
        thresholds,
        np.array(net_benefit_model),
        np.array(net_benefit_treat_all),
        np.array(net_benefit_treat_none),
    )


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

    # --- Collect metrics and curves for all folds ---
    all_metrics = []
    all_fpr = []
    all_tpr = []
    all_precision = []
    all_recall = []
    all_nb_model = []
    all_nb_treat_all = []
    all_nb_treat_none = []
    thresholds_ref = None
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
        rich.print(f"Mean: {mean}, Std: {std}")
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
            kappa = cohen_kappa_score(y_true, y_pred)
            auc = roc_auc_score(y_true, y_prob)
            auc_mean, auc_lo, auc_hi = bootstrap_auc_ci(y_true, y_prob, n_boot=182)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
            all_metrics.append(
                {
                    "acc": acc,
                    "prec": prec,
                    "rec": rec,
                    "f1": f1,
                    "kappa": kappa,
                    "auc": auc,
                    "auc_bootstrap_mean": auc_mean,
                    "auc_bootstrap_lo": auc_lo,
                    "auc_bootstrap_hi": auc_hi,
                    "specificity": specificity,
                }
            )
            from sklearn.metrics import auc as _sk_auc
            from sklearn.metrics import precision_recall_curve, roc_curve

            fpr, tpr, _ = roc_curve(y_true, y_prob)
            all_fpr.append(fpr)
            all_tpr.append(tpr)
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
            all_precision.append(precision_curve)
            all_recall.append(recall_curve)
            thresholds, nb_model, nb_treat_all, nb_treat_none = decision_curve_analysis(
                y_true, y_prob
            )
            if thresholds_ref is None:
                thresholds_ref = thresholds
            all_nb_model.append(nb_model)
            all_nb_treat_all.append(nb_treat_all)
            all_nb_treat_none.append(nb_treat_none)
            # ...existing code for per-fold plots and printing...
            rich.print(
                f"Fold {checkpoint_path.parent.name}: "
                f"Accuracy: {acc * 100:.2f}%, "
                f"Precision: {prec:.4f}, "
                f"Sensitivity(Recall): {rec:.4f}, "
                f"F1: {f1:.4f}, "
                f"Specificity: {specificity:.4f}, "
                f"Kappa: {kappa:.4f}, "
                f"AUC: {auc:.4f}"
                f" AUC bootstrap mean: {auc_mean:.4f}, 95% CI [{auc_lo:.4f}, {auc_hi:.4f}]"
            )
            plots_dir = checkpoint_path.parent / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)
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
            plt.figure()
            plt.plot(
                recall_curve,
                precision_curve,
                label=f"AUC = {float(_sk_auc(recall_curve, precision_curve)):.3f}",
            )
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(f"Precision-Recall Curve - {checkpoint_path.parent.name}")
            plt.legend(loc="lower left")
            pr_path = plots_dir / f"{checkpoint_path.stem}_pr.png"
            plt.savefig(pr_path, dpi=150, bbox_inches="tight")
            plt.close()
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
            plt.figure()
            plt.plot(thresholds, nb_model, label="Model", color="blue")
            plt.plot(
                thresholds, nb_treat_all, label="Treat All", color="red", linestyle="--"
            )
            plt.plot(
                thresholds,
                nb_treat_none,
                label="Treat None",
                color="green",
                linestyle="-.",
            )
            plt.xlabel("Threshold Probability")
            plt.ylabel("Net Benefit")
            plt.title(f"Decision Curve Analysis - {checkpoint_path.parent.name}")
            plt.legend(loc="upper right")
            plt.grid(True, alpha=0.3)
            plt.ylim(bottom=-0.05)
            dca_path = plots_dir / f"{checkpoint_path.stem}_dca.png"
            plt.savefig(dca_path, dpi=150, bbox_inches="tight")
            plt.close()

    # --- Compute and plot mean curves and metrics ---
    if all_metrics:
        # Metrics: mean and std
        import pandas as pd

        metrics_df = pd.DataFrame(all_metrics)
        mean_metrics = metrics_df.mean()
        std_metrics = metrics_df.std()
        rich.print("\n[bold yellow]Mean ± Std metrics across all folds:[/bold yellow]")
        for col in metrics_df.columns:
            mean_val = mean_metrics[col]
            std_val = std_metrics[col]
            rich.print(f"{col}: {mean_val:.4f} ± {std_val:.4f}")

        # ROC/PR/DCA: interpolate to common x for mean
        from scipy.interpolate import interp1d

        # ROC
        mean_fpr = np.linspace(0, 1, 100)
        interp_tprs = [
            np.interp(mean_fpr, fpr, tpr) for fpr, tpr in zip(all_fpr, all_tpr)
        ]
        mean_tpr = np.mean(interp_tprs, axis=0)
        std_tpr = np.std(interp_tprs, axis=0)
        plt.figure()
        plt.plot(mean_fpr, mean_tpr, color="b", label="Mean ROC")
        plt.fill_between(
            mean_fpr,
            mean_tpr - std_tpr,
            mean_tpr + std_tpr,
            color="b",
            alpha=0.2,
            label="Std Dev",
        )
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Mean ROC Curve (all folds)")
        plt.legend(loc="lower right")
        plt.savefig(
            kfold_checkpoint_folder / "mean_roc_curve.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        # PR
        mean_recall = np.linspace(0, 1, 100)
        interp_precisions = [
            np.interp(mean_recall, recall, precision)
            for precision, recall in zip(all_precision, all_recall)
        ]
        mean_precision = np.mean(interp_precisions, axis=0)
        std_precision = np.std(interp_precisions, axis=0)
        plt.figure()
        plt.plot(mean_recall, mean_precision, color="g", label="Mean PR")
        plt.fill_between(
            mean_recall,
            mean_precision - std_precision,
            mean_precision + std_precision,
            color="g",
            alpha=0.2,
            label="Std Dev",
        )
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Mean Precision-Recall Curve (all folds)")
        plt.legend(loc="lower left")
        plt.savefig(
            kfold_checkpoint_folder / "mean_pr_curve.png", dpi=150, bbox_inches="tight"
        )
        plt.close()
        # DCA
        if thresholds_ref is not None:
            interp_nb_model = [
                np.interp(thresholds_ref, thresholds_ref, nb) for nb in all_nb_model
            ]
            mean_nb_model = np.mean(interp_nb_model, axis=0)
            std_nb_model = np.std(interp_nb_model, axis=0)
            plt.figure()
            plt.plot(thresholds_ref, mean_nb_model, color="blue", label="Mean Model")
            plt.fill_between(
                thresholds_ref,
                mean_nb_model - std_nb_model,
                mean_nb_model + std_nb_model,
                color="blue",
                alpha=0.2,
                label="Std Dev",
            )
            plt.plot(
                thresholds_ref,
                np.mean(all_nb_treat_all, axis=0),
                color="red",
                linestyle="--",
                label="Mean Treat All",
            )
            plt.plot(
                thresholds_ref,
                np.mean(all_nb_treat_none, axis=0),
                color="green",
                linestyle="-.",
                label="Mean Treat None",
            )
            plt.xlabel("Threshold Probability")
            plt.ylabel("Net Benefit")
            plt.title("Mean Decision Curve Analysis (all folds)")
            plt.legend(loc="upper right")
            plt.grid(True, alpha=0.3)
            plt.ylim(bottom=-0.05)
            plt.savefig(
                kfold_checkpoint_folder / "mean_dca_curve.png",
                dpi=150,
                bbox_inches="tight",
            )
            plt.close()


if __name__ == "__main__":
    main()
