"""Diagnostic rewards for sampled GainReason responses."""

from itertools import combinations

import torch
import torch.distributed as dist

from src.reward.direct_recommendation_steprule import calculate_reward
from src.reward.interdiv.cot_utils import extract_cot, is_usable_cot
from src.reward.interdiv.similarity import NgramJaccard


_NGRAM = NgramJaccard()


def _group_diversity(cots, usable, group_size):
    scores = [0.0] * len(cots)
    defined = 0
    for start in range(0, len(cots), group_size):
        indices = [i for i in range(start, start + group_size) if usable[i]]
        if len(indices) < 2:
            continue
        defined += len(indices)
        for left, right in combinations(indices, 2):
            distance = _NGRAM.diversity(cots[left], cots[right])
            scores[left] += distance
            scores[right] += distance
        for index in indices:
            scores[index] /= len(indices) - 1
    return scores, defined


def rollout_metrics(responses, answers, targets, group_size, catalog, *, device):
    """Measure a step's rollouts. Consecutive groups share one query.

    Use the same StepRule score as SIDReasoner and a within-query diagnostic
    based on the n-gram scorer. Unscored CoTs contribute zero, with coverage
    recorded separately. Both diagnostics stay outside the training objective.
    """
    n = len(responses)
    if group_size < 1 or not n or n % group_size or len(answers) != n or len(targets) != n:
        raise ValueError("GainReason metrics require aligned, complete rollout groups")

    prefix_scores = [
        calculate_reward(answer, target) if answer is not None else 0.0
        for answer, target in zip(answers, targets)
    ]
    valid = [answer is not None and "".join(answer) in catalog for answer in answers]
    correctness = [score + 0.1 * ok for score, ok in zip(prefix_scores, valid)]
    cots = [extract_cot(response) for response in responses]
    usable = [is_usable_cot(cot) for cot in cots]
    diversity, diversity_defined = _group_diversity(cots, usable, group_size)

    success = [score == 1.0 for score in prefix_scores]
    totals = [
        n, n // group_size, sum(answer is None for answer in answers), sum(valid),
        sum(success), sum(score > 0 for score in prefix_scores),
        sum(cot is not None for cot in cots), sum(usable),
        diversity_defined, sum(correctness), sum(diversity),
        sum(score for score, ok in zip(diversity, success) if ok),
    ]
    extrema = [max(correctness), max(diversity), -min(correctness), -min(diversity)]
    if dist.is_initialized():
        total_tensor = torch.tensor(totals, dtype=torch.float64, device=device)
        extrema_tensor = torch.tensor(extrema, dtype=torch.float64, device=device)
        dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(extrema_tensor, op=dist.ReduceOp.MAX)
        totals, extrema = total_tensor.tolist(), extrema_tensor.tolist()

    (n, n_queries, unparsed, n_valid, exact, n_prefix, n_closed, n_usable,
     diversity_defined, correctness_sum, diversity_sum, success_diversity_sum) = totals
    correct_max, div_max, neg_correct_min, neg_div_min = extrema
    return {
        "n_queries": int(n_queries),
        "n_rollouts": int(n),
        "n_sid_parsed": int(n - unparsed),
        "n_sid_unparsed": int(unparsed),
        "sid_unparsed_rate": unparsed / n,
        "n_sid_valid": int(n_valid),
        "sid_valid_rate": n_valid / n,
        "success_mode": "full",
        "n_sid_exact_match": int(exact),
        "success_rate": exact / n,
        "n_sid_prefix_match": int(n_prefix),
        "prefix_match_rate": n_prefix / n,
        "n_cot_closed": int(n_closed),
        "cot_closed_rate": n_closed / n,
        "n_cot_usable": int(n_usable),
        "cot_usable_rate": n_usable / n,
        "n_diversity_defined": int(diversity_defined),
        "diversity_defined_rate": diversity_defined / n,
        "correctness_reward_type": "steprule",
        "diversity_reward_type": "within_query_ngram_jaccard",
        "similarity": "within_query_ngram_jaccard",
        "ngram_n": _NGRAM.n,
        "correctness_diversity_diagnostics_only": True,
        "critic/correctness_rewards/mean": correctness_sum / n,
        "critic/correctness_rewards/max": correct_max,
        "critic/correctness_rewards/min": -neg_correct_min,
        "critic/diversity_rewards/mean": diversity_sum / n,
        "critic/diversity_rewards/max": div_max,
        "critic/diversity_rewards/min": -neg_div_min,
        "base_reward_mean": correctness_sum / n,
        "intrinsic_mean": diversity_sum / n,
        "td_mean": diversity_sum / n,
        "td_success_mean": success_diversity_sum / exact if exact else 0.0,
    }
