from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import BatchEncoding, Qwen3Config, Qwen3ForCausalLM

from src.train.gainreason_rl import (
    GainReasonPolicy,
    Rollout,
    collect_rollouts,
    prepare_group,
    rollout_answer,
    rollout_loss_terms,
)


def test_packed_scores_match_independent_causal_prefixes():
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
    )).eval()
    model.config._attn_implementation = "sdpa"
    policy = GainReasonPolicy(model, pad_id=0, answer_prefix=[20, 21], temperature=1.0, newline=[22])
    rollouts = [
        Rollout([1, 2, 3], [5, 22, 7, 8], [30, 31, 32], [2, 3, 4], frozenset({2})),
        Rollout([1, 4], [], [33, 34, 35], []),
    ]

    with torch.no_grad():
        packed_scores = policy(rollouts, all_prefixes=True)
        for rollout, packed in zip(rollouts, packed_scores):
            reasoning_scores = packed[:len(rollout.reasoning)]
            target_scores = packed[len(rollout.reasoning):].reshape(-1, len(rollout.target))
            for end, scores in zip([0, *rollout.ends], target_scores):
                before_sid = rollout.prompt + rollout.reasoning[:end]
                if end and end not in rollout.newline_ends:
                    before_sid += [22]
                before_sid += [20, 21]
                inputs = torch.tensor([before_sid + rollout.target[:-1]])
                logits = model(inputs, use_cache=False).logits[0].log_softmax(dim=-1)
                expected = logits[-len(rollout.target):].gather(
                    1, torch.tensor(rollout.target)[:, None]
                ).squeeze(1)
                torch.testing.assert_close(scores, expected, atol=1e-6, rtol=1e-6)
            unpacked = policy([rollout])[0]
            torch.testing.assert_close(reasoning_scores, unpacked[:len(rollout.reasoning)])
            torch.testing.assert_close(target_scores[-1], unpacked[-len(rollout.target):])


def test_sentence_group_advantages_and_utilization_are_detached():
    rollouts = [
        Rollout([1], [2, 3, 4], [5, 6], [1, 3]),
        Rollout([1], [8, 9], [5, 6], [2]),
        Rollout([1], [], [5, 6], []),
    ]
    scores = [
        torch.tensor([-1., -2., -3., -2., -2., -1.9, -1.9, -2., -2.], requires_grad=True),
        torch.tensor([-1., -2., -2., -2., -1.8, -1.8], requires_grad=True),
        torch.tensor([-2., -2.], requires_grad=True),
    ]
    first, second, empty = prepare_group(rollouts, scores, width=0.2, epsilon=1e-8)
    gains = torch.tensor([0.1, -0.1, 0.2])
    normalized = (gains - gains.mean()) / gains.std(unbiased=False)
    torch.testing.assert_close(first.advantages, normalized[[0, 1, 1]])
    torch.testing.assert_close(second.advantages, normalized[[2, 2]])
    assert empty.advantages.numel() == 0
    assert first.utilization_weight.item() == pytest.approx(1.0)
    assert second.utilization_weight.item() == 0.0

    new_logps = torch.tensor([-1., -2., -3., -2., -2.], requires_grad=True)
    pgro, pgru = rollout_loss_terms(first, new_logps, clip_epsilon=0.2)
    loss = pgro + 0.5 * pgru
    loss.backward()
    assert all(logps.grad is None for logps in scores)
    torch.testing.assert_close(new_logps.grad[:3], -first.advantages / 3)
    torch.testing.assert_close(new_logps.grad[3:], torch.full((2,), -0.5))


def test_collect_rollouts_keeps_sampled_answers_for_sidreasoner_parser():
    protocol = SimpleNamespace(
        eos_ids=(0,), response_stop_ids=(0,), reasoning_stop_ids=(0, 2),
    )
    tokenizer = Mock(pad_token_id=0)
    tokenizer.pad.return_value = BatchEncoding({
        "input_ids": torch.tensor([[10], [10]]),
        "attention_mask": torch.ones(2, 1, dtype=torch.long),
    })
    tokens = {1: "Reasoning", 2: "</think>\n\n", 3: "<a_1>", 4: "<b_2>", 5: "<c_3>"}
    tokenizer.decode.side_effect = lambda ids, **kwargs: "".join(tokens[token] for token in ids)
    tokenizer.batch_decode.side_effect = lambda rows, **kwargs: [tokenizer.decode(ids) for ids in rows]
    policy = Mock()
    policy.model.device = torch.device("cpu")
    policy.model.generate.return_value = torch.tensor([
        [10, 1, 2, 3, 4, 5, 0],
        [10, 1, 2, 3, 4, 0, 0],
    ])
    policy.side_effect = lambda rollouts, **kwargs: [torch.zeros(7) for rollout in rollouts]
    cfg = {
        "group_size": 2, "max_reasoning_tokens": 6, "max_segments": 20, "temperature": 1.0,
        "rollout_batch_size": 2, "forward_batch_size": 2, "pgru_width": 0.2, "advantage_epsilon": 1e-8,
    }

    complete, incomplete = collect_rollouts(policy, tokenizer, [([10], [6, 7, 8])], protocol, cfg)
    assert policy.model.generate.call_args.kwargs["generation_config"].eos_token_id == [0]
    assert complete.rollout.reasoning == incomplete.rollout.reasoning == [1]
    assert complete.rollout.target == [6, 7, 8]
    assert rollout_answer(complete.rollout.response, 3, wrapped=False) == ["<a_1>", "<b_2>", "<c_3>"]
    assert rollout_answer(incomplete.rollout.response, 3, wrapped=False) is None
    assert rollout_answer(
        "Reasoning</think>\n\n<|sid_begin|><a_1><b_2><c_3><|sid_end|>", 3, wrapped=True,
    ) == ["<a_1>", "<b_2>", "<c_3>"]
