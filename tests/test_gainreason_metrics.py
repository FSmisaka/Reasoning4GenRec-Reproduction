import pytest

from src.reward.sid_rewards.base import extract_solution
from src.train.gainreason_metrics import rollout_metrics


def test_rollout_metrics_distinguish_parsing_catalog_validity_and_correctness():
    target = ["<a_1>", "<b_2>", "<c_3>"]
    wrong = ["<a_1>", "<b_9>", "<c_3>"]
    responses = [
        "alpha beta gamma delta epsilon</think>" + "".join(target),
        "alpha beta gamma delta zeta</think>" + "".join(wrong),
        "too short</think><x><y><z>",
        "unfinished " + "".join(target),
    ]
    answers = [extract_solution(response) for response in responses]
    metrics = rollout_metrics(
        responses, answers, [target] * 4, 2, {"".join(target)}, device="cpu",
    )

    assert metrics["n_queries"] == 2
    assert metrics["n_rollouts"] == 4
    assert metrics["n_sid_unparsed"] == 1
    assert metrics["sid_unparsed_rate"] == 0.25
    assert metrics["sid_valid_rate"] == 0.25
    assert metrics["success_rate"] == 0.25
    assert metrics["prefix_match_rate"] == 0.5
    assert metrics["n_cot_closed"] == 3
    assert metrics["cot_closed_rate"] == 0.75
    assert metrics["cot_usable_rate"] == 0.5
    assert metrics["diversity_defined_rate"] == 0.5
    assert metrics["critic/correctness_rewards/mean"] == pytest.approx((1.1 + 0.25) / 4)
    assert metrics["critic/correctness_rewards/min"] == 0.0
    assert metrics["critic/correctness_rewards/max"] == 1.1
    assert metrics["critic/diversity_rewards/mean"] == pytest.approx((1 - 4 / 6) / 2)
    assert metrics["td_success_mean"] == pytest.approx(1 - 4 / 6)


def test_rollout_metrics_have_zero_diversity_without_reference():
    response = "alpha beta gamma delta epsilon</think>"
    metrics = rollout_metrics(
        [response], [None], [("<a_1>", "<b_2>", "<c_3>")], 1, set(), device="cpu",
    )
    assert metrics["sid_unparsed_rate"] == 1.0
    assert metrics["cot_usable_rate"] == 1.0
    assert metrics["diversity_defined_rate"] == 0.0
    assert metrics["critic/diversity_rewards/mean"] == 0.0
