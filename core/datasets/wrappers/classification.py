import torch
import torchvision
from PIL.Image import Image as PILImage
from tensordict import TensorClass
from torchvision.tv_tensors import Image

from core.domain.classification import Label
from core.types.data import ClassMapping, TypedDataset


class ImageClassificationSample(TensorClass):
    images: Image | PILImage
    labels: Label


class TypedDatasetFolder(TypedDataset[ImageClassificationSample]):
    def __init__(self, dataset_folder: torchvision.datasets.DatasetFolder):
        self.dataset_folder = dataset_folder
        self.class_mapping = ClassMapping.from_classes(dataset_folder.classes)

    def __len__(self) -> int:
        return len(self.dataset_folder)

    def __getitem__(self, index: int) -> ImageClassificationSample:
        image, label = self.dataset_folder[index]

        return ImageClassificationSample(
            images=Image(image),
            labels=Label._wrap(
                torch.tensor(label), num_classes=self.class_mapping.num_classes
            ),
            batch_size=[],
        )
