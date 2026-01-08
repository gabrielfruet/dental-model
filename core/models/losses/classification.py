import torch
from torch import Tensor, nn
from torchvision import tv_tensors
from torchvision.ops import sigmoid_focal_loss

from core.domain.classification import ClassLogits, Label
from core.types.model import ModelLoss

ClassificationLoss = ModelLoss[ClassLogits, Label]


class CrossEntropyLoss(ClassificationLoss):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, output: ClassLogits, target: Label) -> Tensor:
        return self.loss_fn(output, target)


class BCELoss(ClassificationLoss):
    def __init__(self, pos_weight: float = 1.0):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

    def forward(self, output: ClassLogits, target: Label) -> Tensor:
        if output.size(-1) == 1:
            output = ClassLogits._wrap(
                output.squeeze(-1), num_classes=output.num_classes
            )

        return self.loss_fn(output, target.float())


class BinaryFocalLoss(ClassificationLoss):
    def __init__(
        self, alpha: float = 0.25, gamma: float = 2.0, pos_weight: float = 1.0
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = torch.tensor(pos_weight)
        self.focal_loss = sigmoid_focal_loss

    def forward(self, output: ClassLogits, target: Label) -> Tensor:
        if output.size(-1) == 1:
            output = ClassLogits._wrap(
                output.squeeze(-1), num_classes=output.num_classes
            )

        loss = self.focal_loss(
            inputs=output,
            targets=target.float(),
            alpha=self.alpha,
            gamma=self.gamma,
            reduction="none",
        )

        if self.pos_weight != 1.0:
            pos_mask = target == 1
            loss[pos_mask] = loss[pos_mask] * self.pos_weight

        return loss.mean()
