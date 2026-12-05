from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from src.train.gainreason_metrics import training_metrics


def _trajectory(gains, weight, reasoning_tokens):
    return SimpleNamespace(
        sentence_gains=torch.tensor(gains),
        utilization_weight=torch.tensor(weight),
        rollout=SimpleNamespace(reasoning=[0] * reasoning_tokens),
    )


def test_training_metrics_report_gainreason_objective_and_sid_parse_failures():
    trajectories = [
        _trajectory([0.2, -0.1, 0.0], 0.2, 5),
        _trajectory([0.3], 0.7, 2),
        _trajectory([], 0.0, 0),
    ]
    metrics = training_metrics(trajectories, torch.tensor([-0.2, 1.2]), 0.5, n_sid_unparsed=1)

    assert metrics == pytest.approx({
        "n_rollouts": 3,
        "n_sid_unparsed": 1,
        "sid_unparsed_rate": 1 / 3,
        "loss": 0.4,
        "pgro_loss": -0.2,
        "pgru_loss": 1.2,
        "pg_sentence_mean": 0.1,
        "pg_positive_sentence_rate": 0.5,
        "pg_trajectory_mean": 0.4 / 3,
        "pgru_utilization_mean": 0.3,
        "pgru_active_rate": 2 / 3,
        "reasoning_tokens_mean": 7 / 3,
        "n_reasoning_sentences": 4,
    })


def test_training_metrics_handle_all_rollouts_without_reasoning():
    metrics = training_metrics(
        [_trajectory([], 0.0, 0)], torch.zeros(2), 0.5, n_sid_unparsed=1,
    )

    assert metrics["sid_unparsed_rate"] == 1.0
    assert metrics["n_reasoning_sentences"] == 0
    assert metrics["reasoning_tokens_mean"] == 0.0
    assert metrics["pg_sentence_mean"] == 0.0
    assert metrics["pg_positive_sentence_rate"] == 0.0
    assert metrics["pg_trajectory_mean"] == 0.0


def test_training_metrics_reduce_counts_and_weighted_totals_once(monkeypatch):
    local = [_trajectory([0.2], 0.2, 3)]
    remote = [_trajectory([0.3, -0.2], 0.0, 6), _trajectory([], 0.5, 0)]
    local_loss = torch.tensor([1.0, -0.1])
    remote_loss = torch.tensor([0.1, 0.2])
    expected = training_metrics(
        local + remote, (local_loss + 2 * remote_loss) / 3, 0.5, n_sid_unparsed=1,
    )

    packets = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    def all_reduce(tensor, *, op):
        assert op == dist.ReduceOp.SUM
        packets.append(tensor.clone())
        if len(packets) > 1:
            tensor.add_(packets[0])

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    training_metrics(remote, remote_loss, 0.5, n_sid_unparsed=1)
    assert len(packets) == 1
    metrics = training_metrics(local, local_loss, 0.5, n_sid_unparsed=0)

    assert len(packets) == 2
    assert metrics == pytest.approx(expected)
