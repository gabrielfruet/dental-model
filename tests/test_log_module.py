import torch

from core.log.module import ignite_scheduler_configuration, optimizer_hparams


def test_optimizer_hparams_single_group():
    model_params = [torch.nn.Parameter(torch.randn(2, 2))]
    optimizer = torch.optim.SGD(model_params, lr=0.01, momentum=0.9)

    hparams = optimizer_hparams(optimizer)

    assert hparams["lr"] == 0.01
    assert hparams["momentum"] == 0.9
    assert "weight_decay" in hparams


def test_optimizer_hparams_multiple_groups():
    model_params1 = [torch.nn.Parameter(torch.randn(2, 2))]
    model_params2 = [torch.nn.Parameter(torch.randn(3, 3))]
    optimizer = torch.optim.SGD(
        [
            {"params": model_params1, "lr": 0.01, "momentum": 0.9},
            {"params": model_params2, "lr": 0.001, "momentum": 0.8},
        ]
    )

    hparams_group_0 = optimizer_hparams(optimizer, group=0)
    hparams_group_1 = optimizer_hparams(optimizer, group=1)

    assert hparams_group_0["lr"] == 0.01
    assert hparams_group_0["momentum"] == 0.9

    assert hparams_group_1["lr"] == 0.001
    assert hparams_group_1["momentum"] == 0.8


def test_optimizer_hparams_all_groups():
    model_params1 = [torch.nn.Parameter(torch.randn(2, 2))]
    model_params2 = [torch.nn.Parameter(torch.randn(3, 3))]
    optimizer = torch.optim.SGD(
        [
            {"params": model_params1, "lr": 0.01, "momentum": 0.9},
            {"params": model_params2, "lr": 0.001, "momentum": 0.8},
        ]
    )

    all_hparams = optimizer_hparams(optimizer, group=None)

    assert all_hparams["group_0.lr"] == 0.01
    assert all_hparams["group_0.momentum"] == 0.9

    assert all_hparams["group_1.lr"] == 0.001
    assert all_hparams["group_1.momentum"] == 0.8


def test_ignite_scheduler_configuration():
    from ignite.handlers import CosineAnnealingScheduler

    model_params = [torch.nn.Parameter(torch.randn(2, 2))]
    optimizer = torch.optim.SGD(model_params, lr=0.1)

    scheduler = CosineAnnealingScheduler(optimizer, "lr", 0.1, 0.001, 100)

    config = ignite_scheduler_configuration(scheduler)

    assert config["state"]["param_name"] == "lr"
    assert config["state"]["start_value"] == 0.1
    assert config["state"]["end_value"] == 0.001
    assert config["state"]["cycle_size"] == 100


def test_ignite_concat_scheduler_configuration():
    from ignite.handlers import ConcatScheduler, CosineAnnealingScheduler

    model_params = [torch.nn.Parameter(torch.randn(2, 2))]
    optimizer = torch.optim.SGD(model_params, lr=0.1)

    scheduler1 = CosineAnnealingScheduler(optimizer, "lr", 0.1, 0.01, 50)
    scheduler2 = CosineAnnealingScheduler(optimizer, "lr", 0.01, 0.001, 50)

    concat_scheduler = ConcatScheduler(
        schedulers=[scheduler1, scheduler2], durations=[50]
    )

    config = ignite_scheduler_configuration(concat_scheduler)

    assert config["type"] == "ConcatScheduler"
    assert config["durations"] == [50]
    assert len(config["schedulers"]) == 2
    assert config["schedulers"][0]["state"]["param_name"] == "lr"
    assert config["schedulers"][1]["state"]["param_name"] == "lr"
