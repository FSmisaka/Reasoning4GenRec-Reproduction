"""Summarize GainReason optimization and SID parsing for one training step."""

import torch
import torch.distributed as dist


def training_metrics(trajectories, loss_terms, pgru_weight, *, n_sid_unparsed):
    """Aggregate local rollout diagnostics and losses over all training ranks."""
    n_rollouts = len(trajectories)
    gains = torch.cat([trajectory.sentence_gains for trajectory in trajectories])
    weights = torch.stack([trajectory.utilization_weight for trajectory in trajectories])
    counts = gains.new_tensor((
        n_rollouts,
        n_sid_unparsed,
        gains.numel(),
        sum(len(trajectory.rollout.reasoning) for trajectory in trajectories),
    ))
    totals = torch.cat((
        loss_terms.detach() * n_rollouts,
        torch.stack((gains.sum(), (gains > 0).sum(), weights.sum(), (weights > 0).sum())),
        counts,
    ))
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    (
        pgro, pgru, gain_sum, positive_gains, weight_sum, active_weights,
        n_rollouts, n_sid_unparsed, n_sentences, n_reasoning_tokens,
    ) = totals.tolist()
    pgro, pgru = pgro / n_rollouts, pgru / n_rollouts
    return {
        "n_rollouts": int(n_rollouts),
        "n_sid_unparsed": int(n_sid_unparsed),
        "sid_unparsed_rate": n_sid_unparsed / n_rollouts,
        "loss": pgro + pgru_weight * pgru,
        "pgro_loss": pgro,
        "pgru_loss": pgru,
        "pg_sentence_mean": gain_sum / n_sentences if n_sentences else 0.0,
        "pg_positive_sentence_rate": positive_gains / n_sentences if n_sentences else 0.0,
        "pg_trajectory_mean": gain_sum / n_rollouts,
        "pgru_utilization_mean": weight_sum / n_rollouts,
        "pgru_active_rate": active_weights / n_rollouts,
        "reasoning_tokens_mean": n_reasoning_tokens / n_rollouts,
        "n_reasoning_sentences": int(n_sentences),
    }
