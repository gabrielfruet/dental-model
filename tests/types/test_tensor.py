from dataclasses import dataclass

import pytest
import torch

from core.types.tensor import SemanticTensor


def test_semantic_tensor_creation():
    from core.types.tensor import SemanticTensor

    tensor = torch.randn(3, 224, 224)
    semantic_tensor = SemanticTensor.from_tensors(tensor)

    assert isinstance(semantic_tensor, SemanticTensor)
    assert torch.equal(semantic_tensor.tensor, tensor)


def test_semantic_tensor_to_device():
    from core.types.tensor import SemanticTensor

    tensor = torch.randn(3, 224, 224)
    semantic_tensor = SemanticTensor.from_tensors(tensor)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    moved_tensor = semantic_tensor.to(device)

    assert moved_tensor.tensor.device.type == device.type


def test_semantic_tensor_as_tensors():
    from core.types.tensor import SemanticTensor

    tensor = torch.randn(3, 224, 224)
    semantic_tensor = SemanticTensor.from_tensors(tensor)

    tensors = semantic_tensor.as_tensors()

    assert isinstance(tensors, tuple)
    assert len(tensors) == 1
    assert torch.equal(tensors[0], tensor)


def test_semantic_tensor_container_creation():
    from core.types.tensor import SemanticTensor, SemanticTensorContainer

    tensor1 = torch.randn(3, 224, 224)
    tensor2 = torch.randn(10)

    @dataclass
    class DummyContainer(SemanticTensorContainer):
        image: SemanticTensor
        label: SemanticTensor

    container = DummyContainer(
        image=tensor1,
        label=tensor2,
    )

    assert isinstance(container.image, SemanticTensor)
    assert torch.equal(container.image.tensor, tensor1)
    assert isinstance(container.label, SemanticTensor)
    assert torch.equal(container.label.tensor, tensor2)


def test_semantic_tensor_container_as_tensors():
    from core.types.tensor import SemanticTensor, SemanticTensorContainer

    tensor1 = torch.randn(3, 224, 224)
    tensor2 = torch.randn(10)

    @dataclass
    class DummyContainer(SemanticTensorContainer):
        image: SemanticTensor
        label: SemanticTensor

    container = DummyContainer(
        image=SemanticTensor(tensor1),
        label=SemanticTensor(tensor2),
    )

    tensors = container.as_tensors()

    assert isinstance(tensors, tuple)
    assert len(tensors) == 2
    assert torch.equal(tensors[0], tensor1)
    assert torch.equal(tensors[1], tensor2)


def test_semantic_tensor_container_from_tensors():
    from core.types.tensor import SemanticTensor, SemanticTensorContainer

    tensor1 = torch.randn(3, 224, 224)
    tensor2 = torch.randn(10)

    @dataclass
    class DummyContainer(SemanticTensorContainer):
        image: SemanticTensor
        label: SemanticTensor

    container = DummyContainer.from_tensors(tensor1, tensor2)

    assert isinstance(container.image, SemanticTensor)
    assert torch.equal(container.image.tensor, tensor1)
    assert isinstance(container.label, SemanticTensor)
    assert torch.equal(container.label.tensor, tensor2)


def test_semantic_tensor_container_as_tensors_from_tensors():
    from core.types.tensor import SemanticTensor, SemanticTensorContainer

    tensor1 = torch.randn(3, 224, 224)
    tensor2 = torch.randn(10)

    @dataclass
    class DummyContainer(SemanticTensorContainer):
        image: SemanticTensor
        label: SemanticTensor

    container = DummyContainer(
        image=SemanticTensor(tensor1),
        label=SemanticTensor(tensor2),
    )
    tensors = container.as_tensors()
    container2 = DummyContainer.from_tensors(*tensors)

    assert isinstance(container2.image, SemanticTensor)
    assert torch.equal(container2.image.tensor, tensor1)
    assert isinstance(container2.label, SemanticTensor)
    assert torch.equal(container2.label.tensor, tensor2)


class test_semantic_tensor_container_to_device:
    from core.types.tensor import SemanticTensor, SemanticTensorContainer

    tensor1 = torch.randn(3, 224, 224)
    tensor2 = torch.randn(10)

    @dataclass
    class DummyContainer(SemanticTensorContainer):
        image: SemanticTensor
        label: SemanticTensor

    container = DummyContainer(
        image=SemanticTensor(tensor1),
        label=SemanticTensor(tensor2),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    moved_container = container.to(device)

    assert moved_container.image.tensor.device.type == device.type
    assert moved_container.label.tensor.device.type == device.type
