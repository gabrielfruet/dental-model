import json
from typing import Any, Callable, Collection, Dict, List, Optional, Union

import torch
from ignite.metrics import Fbeta, Metric, MetricsLambda, Precision, Recall
from jaxtyping import Float, Int
from torch import Tensor


def ClassificationReport(
    beta: int = 1,
    output_dict: bool = False,
    output_transform: Callable[
        [Any], tuple[Float[Tensor, "batch classes"], Int[Tensor, "batch"]]
    ] = lambda x: x,
    device: Union[str, torch.device] = torch.device("cpu"),
    is_multilabel: bool = False,
    labels: Optional[List[str]] = None,
) -> MetricsLambda:
    # setup all the underlying metrics
    precision = Precision(
        average=False,
        is_multilabel=is_multilabel,
        output_transform=output_transform,
        device=device,
    )
    recall = Recall(
        average=False,
        is_multilabel=is_multilabel,
        output_transform=output_transform,
        device=device,
    )
    fbeta = Fbeta(beta, average=False, precision=precision, recall=recall)
    entropy = DistributionEntropy(
        output_transform=lambda x: output_transform(x)[0],
        device=device,
    )

    averaged_precision = precision.mean()
    averaged_recall = recall.mean()
    averaged_fbeta = fbeta.mean()

    def _wrapper(
        re: torch.Tensor,
        pr: torch.Tensor,
        f: torch.Tensor,
        e: torch.Tensor,
        a_re: torch.Tensor,
        a_pr: torch.Tensor,
        a_f: torch.Tensor,
    ) -> Union[Collection[str], Dict]:
        if pr.shape != re.shape:
            raise ValueError(
                "Internal error: Precision and Recall have mismatched shapes: "
                f"{pr.shape} vs {re.shape}. Please, open an issue "
                "with a reference on this error. Thank you!"
            )
        dict_obj = {}
        for idx, p_label in enumerate(pr):
            dict_obj[_get_label_for_class(idx)] = {
                "precision": p_label.item(),
                "recall": re[idx].item(),
                f"f{beta}-score": f[idx].item(),
            }

        dict_obj["macro avg"] = {
            "precision": a_pr.item(),
            "recall": a_re.item(),
            f"f{beta}-score": a_f.item(),
            "entropy": e,
        }

        return dict_obj if output_dict else json.dumps(dict_obj)

    # helper method to get a label for a given class
    def _get_label_for_class(idx: int) -> str:
        return labels[idx] if labels else str(idx)

    return MetricsLambda(
        _wrapper,
        recall,
        precision,
        fbeta,
        entropy,
        averaged_recall,
        averaged_precision,
        averaged_fbeta,
    )


class DistributionEntropy(Metric):
    """Computes the entropy of a probability distribution.

    Args:
        eps: A small value to avoid log(0).
        output_transform: A callable that is used to transform the
            :class:`~ignite.engine.engine.Engine`'s ``process_function``'s output into the
            form expected by the metric.
        device: Specifies which device updates are accumulated on. By default, CPU.
    """

    def __init__(
        self,
        eps: float = 1e-12,
        output_transform=lambda x: x,
        device: torch.device | str = "cpu",
    ):
        super().__init__(output_transform=output_transform, device=device)
        self.eps = eps

    def reset(self) -> None:
        super().reset()
        self._sum_entropy = 0.0
        self._num_examples = 0

    def update(self, output) -> None:
        y_pred = output
        # Ensure y_pred is a probability distribution
        y_pred = torch.clamp(y_pred, self.eps, 1.0)
        entropy = -torch.sum(y_pred * torch.log(y_pred), dim=1)
        self._sum_entropy += torch.sum(entropy).item()
        self._num_examples += y_pred.size(0)

    def compute(self) -> float:
        if self._num_examples == 0:
            raise ValueError(
                "Entropy must have at least one example before it can be computed"
            )
        return self._sum_entropy / self._num_examples
