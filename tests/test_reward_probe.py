"""Exercise Stage 2 cache replay with test split keys and real reward functions."""

import asyncio
import json
import sys
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from src.data.sidreasoner_niche_preprocess import build_popularity
from src.eval.sidreasoner_reward_mini_probe import main as mini_main
from src.eval.sidreasoner_reward_probe import analyze, configure_reward, main
from src.eval.sidreasoner_rollout_cache import CACHE_VERSION, generate_batch
from src.reward.sid_rewards.base import BEAM_SEP, extract_sid_tokens

GT = "<a_1><b_2><c_3>"
MISS = "<a_1><b_2><c_4>"
SHARED = "one two three four five"
RARE = "alpha one gamma delta epsilon"


def query(index, cot_beams):
    return {
        "extra_info": {"split": "test", "index": index},
        "data_source": "rec/Video_Games",
        "ground_truth": GT,
        "history": [{"sid": f"<a_{index}><b_0><c_0>", "title": f"Game {index}"}],
        "rollouts": [
            {
                "solution_str": f"{cot}</think>\n\n{sid}",
                "beam_search_results": beams,
            }
            for cot, sid, beams in cot_beams
        ],
    }


def test_llmjudge_probe_reports_raw_similarity_with_two_valid_neighbors(tmp_path, monkeypatch):
    from src.reward.interdiv.llmjudge import LLMJudge, split_block

    dimensions = ("position", "relation", "profile")
    scores_by_mean = {
        0: (0, 0, 0),
        1: (0, 1, 2),
        2: (4, 1, 1),
        3: (4, 3, 2),
        4: (4, 4, 4),
    }
    monkeypatch.setenv("DATASET", "games")
    monkeypatch.setenv("SID_SET", "official")
    monkeypatch.delenv("JUDGE_AUTOSTART", raising=False)
    embeddings = tmp_path / "users.npz"
    np.savez(
        embeddings, split=["test"] * 7, index=np.arange(7), embeddings=np.eye(7),
        history_items=np.arange(7).reshape(-1, 1),
        meta=json.dumps({"category": "Video_Games"}),
    )
    wrong = "<a_9><b_9><c_9>"
    batch = {"queries": [
        query(0, [("Rollout zero prefers arcade racing", GT, [GT]), (SHARED, wrong, [GT])]),
        query(1, [(SHARED, GT, [GT]), (RARE, GT, [GT])]),
        query(2, [(SHARED, GT, [GT]), ("short", GT, [GT])]),
        query(3, [("Rollout three prefers racing accessories", wrong, [GT]), (RARE, wrong, [GT])]),
    ]}
    batch["queries"][3]["rollouts"][1]["solution_str"] = "<think> reasoning without closing tag"
    one_neighbor_batch = {"queries": [
        query(i, [(SHARED, GT, [GT]), (RARE, GT, [GT])]) for i in (4, 5)
    ]}
    no_neighbor_batch = {"queries": [query(6, [(SHARED, GT, [GT]), (RARE, GT, [GT])])]}
    meta = {
        "cache_version": CACHE_VERSION, "category": "Video_Games", "sid_suffix": "",
        "model": "unused", "rollout_n": 2, "sid_length": 3, "n_queries": 7,
    }
    cache = tmp_path / "cache.jsonl"
    cache.write_text("".join(
        json.dumps(entry) + "\n"
        for entry in ({"meta": meta}, batch, one_neighbor_batch, no_neighbor_batch)
    ))
    cfg = {
        "data": {"categories": {"games": "Video_Games"}},
        "rl": {"inter_query_diversity": {
            "user_embedding_path": str(embeddings), "reference_mode": "prefix",
            "td_norm": "group_rank",
        }},
    }

    def judge_pairs(self, pairs):
        self.last_parsed = []
        results = []
        for target, reference in pairs:
            history, cot = split_block(target)
            neighbor = int(split_block(reference)[0].rsplit(" ", 1)[1])
            assert neighbor != 3  # Neither rollout for this neighbor passes reference_mode.
            ok, score = True, 2
            if history.endswith("Game 0"):
                if cot == SHARED:
                    ok = neighbor != 2  # One real 0.5 and one fallback 0.5.
                else:
                    score = {1: 1, 2: 3}[neighbor]
            elif history.endswith("Game 3"):
                score = {0: 0, 1: 2, 2: 4}[neighbor]
            self.last_parsed.append(ok)
            results.append(dict(zip(dimensions, scores_by_mean[score] if ok else (2,) * 3)))
        return results

    monkeypatch.setattr(LLMJudge, "judge_pairs", judge_pairs)
    args = ["--cache", str(cache), "--diversity", "llmjudge", "--correctness", "rollout-beam"]
    out = main(args + ["--out", str(tmp_path / "judge.json")], cfg)
    report = json.loads(out.read_text())
    # Count all submitted pairs across batches, even when the source rollout
    # misses the target or has too few valid neighbors for the existing summary.
    assert report["reward_specific"]["score_distribution"] == {
        "submitted_pair_count": 17,
        "parsed_pair_count": 16,
        "fallback_pair_count": 1,
        "counts": {
            "position": {"4": 14, "3": 0, "2": 0, "1": 0, "0": 2},
            "relation": {"4": 1, "3": 1, "2": 0, "1": 13, "0": 1},
            "profile": {"4": 1, "3": 0, "2": 2, "1": 12, "0": 1},
        },
    }
    summary = report["reward_specific"]["neighbor_similarity"]
    rollouts = {(row["query"]["index"], row["rollout_index"]): row for row in summary["rollouts"]}
    assert set(rollouts) == {(0, 0), (1, 0), (1, 1), (2, 0), (3, 0)}
    assert rollouts[0, 0] == {
        "query": {"split": "test", "index": 0}, "rollout_index": 0,
        "n_valid_neighbors": 2, "mean": 0.5, "std": 0.25,
    }
    assert rollouts[3, 0]["n_valid_neighbors"] == 3
    assert rollouts[3, 0]["std"] == pytest.approx((1 / 6) ** 0.5)
    assert summary["eligible_rollout_count"] == report["eligible_case_count"] == 5
    assert summary["compared_pair_count"] == 11
    assert summary["mean_of_rollout_means"] == 0.5
    assert summary["mean_of_rollout_stds"] == pytest.approx((0.25 + (1 / 6) ** 0.5) / 5)
    failed_case = next(case for case in report["cases"] if case["query"]["index"] == 3)
    assert not failed_case["success"]
    assert sorted(ref["pair_judge_similarity"] for ref in failed_case["references"]) == [0, 0.5, 1]

    out = main(args + [
        "--reward-kwargs", "top_k_neighbors=1", "--out", str(tmp_path / "one_neighbor.json"),
    ], cfg)
    assert json.loads(out.read_text())["reward_specific"]["neighbor_similarity"] == {
        "eligible_rollout_count": 0, "compared_pair_count": 0,
        "mean_of_rollout_means": None, "mean_of_rollout_stds": None, "rollouts": [],
    }


def test_llmjudge_probe_manages_local_service_and_preserves_external_overrides(tmp_path, monkeypatch):
    from src.reward.interdiv import judge_server
    from src.reward.interdiv.llmjudge import LLMJudge, SCORE_KEYS

    monkeypatch.setenv("DATASET", "games")
    monkeypatch.setenv("SID_SET", "official")
    monkeypatch.setenv("JUDGE_AUTOSTART", "1")
    for key in ("JUDGE_URL", "JUDGE_MODEL", "JUDGE_MODEL_PATH", "JUDGE_CONCURRENCY"):
        monkeypatch.delenv(key, raising=False)

    embeddings = tmp_path / "users.npz"
    np.savez(
        embeddings, split=["test"] * 2, index=[0, 1], embeddings=np.eye(2),
        history_items=[[0], [1]], meta=json.dumps({"category": "Video_Games"}),
    )
    cache = tmp_path / "cache.jsonl"
    cache.write_text(json.dumps({"meta": {
        "cache_version": CACHE_VERSION, "category": "Video_Games", "sid_suffix": "",
        "model": "unused", "rollout_n": 1, "sid_length": 3, "n_queries": 2, "batch_size": 2,
    }}) + "\n" + json.dumps({"queries": [
        query(i, [(SHARED, GT, [GT])]) for i in range(2)
    ]}) + "\n")
    cfg = {
        "data": {"categories": {"games": "Video_Games"}},
        "model": {"base_model": "configured-base"},
        "rl": {"inter_query_diversity": {
            "user_embedding_path": str(embeddings), "judge_model": "configured-name",
            "judge_model_path": "configured-judge",
            "judge_concurrency": 32,
        }},
    }
    managed_url = "http://127.0.0.1:9000/v1"
    events = []

    @contextmanager
    def fake_local_judge(**kwargs):
        events.append(kwargs)
        try:
            yield managed_url, kwargs["concurrency"] or 64
        finally:
            events.append("stopped")

    def judge_pairs(self, pairs):
        if self.base_url == managed_url:
            assert self.model == events[-1]["model_name"]
        self.last_parsed = [True] * len(pairs)
        return [dict.fromkeys(SCORE_KEYS, 4) for _ in pairs]

    monkeypatch.setattr(judge_server, "local_judge", fake_local_judge)
    monkeypatch.setattr(LLMJudge, "judge_pairs", judge_pairs)
    args = ["--cache", str(cache), "--diversity", "llmjudge", "--correctness", "rollout-beam",
            "--out", str(tmp_path / "judge.json")]

    def settings(extra=(), *, run=main):
        out = run([*args, *extra], cfg)
        return json.loads(out.read_text())["meta"]["settings"]["diversity"]

    local = settings()
    assert local["judge_base_url"] == managed_url
    assert local["judge_concurrency"] == 64
    assert events == [{"profile": "probe", "model_name": "configured-name", "concurrency": None,
                       "model_path": "configured-judge"}, "stopped"]
    assert cfg["rl"]["inter_query_diversity"]["judge_concurrency"] == 32

    checkpoint = tmp_path / "Qwen3-8B"
    checkpoint.mkdir()
    env_path = tmp_path / "env-model"
    monkeypatch.setenv("JUDGE_MODEL_PATH", str(env_path))
    env_model = settings()
    assert events[-2]["model_path"] == str(env_path)
    assert env_model["judge_model"] == "env-model"

    explicit_alias = settings(["--reward-kwargs", "judge_model=explicit-alias"])
    assert events[-2]["model_path"] == str(env_path)
    assert explicit_alias["judge_model"] == "explicit-alias"

    monkeypatch.delenv("JUDGE_MODEL_PATH")
    monkeypatch.setenv("JUDGE_MODEL", "Qwen3-1.7B")
    small_judge = settings()
    assert events[-2]["model_path"] == "configured-base"
    assert small_judge["judge_model"] == "Qwen3-1.7B"
    monkeypatch.delenv("JUDGE_MODEL")
    monkeypatch.setenv("JUDGE_MODEL_PATH", str(env_path))

    monkeypatch.delenv("JUDGE_AUTOSTART")
    large_judge = settings(["--judge-model-path", str(checkpoint)])
    assert events[-2] == {"profile": "probe", "model_name": "Qwen3-8B", "concurrency": None,
                          "model_path": str(checkpoint)}
    assert large_judge["judge_model"] == "Qwen3-8B"
    assert large_judge["judge_model_path"] == str(checkpoint)
    assert large_judge["model_path"] == "unused"

    stage1_path = "runs/sidreasoner/Video_Games_stage1_sft/final_checkpoint"
    stage1 = settings(["--judge-stage1"], run=mini_main)
    assert events[-2] == {"profile": "probe", "model_name": "SIDReasoner-Stage1",
                          "concurrency": None, "model_path": stage1_path}
    assert stage1["judge_model"] == "SIDReasoner-Stage1"
    assert stage1["judge_model_path"].endswith(f"/{stage1_path}")
    assert stage1["model_path"] == "unused"

    cfg["training"] = {"sft": {"out": str(tmp_path / "custom-sft")}}
    custom_sft = settings(["--judge-stage1", "--reward-kwargs", "judge_model=custom-stage1"])
    assert custom_sft["judge_model_path"] == str(tmp_path / "custom-sft" / "final_checkpoint")
    assert custom_sft["judge_model"] == "custom-stage1"
    events.clear()

    monkeypatch.setenv("JUDGE_URL", "http://judge.example:8000/v1")
    monkeypatch.setenv("JUDGE_MODEL", "env-name")
    monkeypatch.setenv("JUDGE_CONCURRENCY", "12")
    external = settings(["--reward-kwargs", "judge_model=cli-name"])
    assert external["judge_base_url"] == "http://judge.example:8000/v1"
    assert external["judge_model"] == "cli-name"
    assert external["judge_concurrency"] == 12
    assert not events

    cli = settings(["--reward-kwargs", "judge_base_url=http://other.example:8000/v1",
                    "--reward-kwargs", "judge_concurrency=8"])
    assert cli["judge_base_url"] == "http://other.example:8000/v1"
    assert cli["judge_model"] == "env-name"
    assert cli["judge_concurrency"] == 8
    assert not events

    with pytest.raises(SystemExit) as error:
        settings(["--judge-model-path", str(checkpoint)])
    assert error.value.code == 2
    with pytest.raises(SystemExit) as error:
        settings(["--judge-stage1"])
    assert error.value.code == 2
    assert not events


def test_llmjudge_probe_samples_response_metadata_across_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("DATASET", "games")
    monkeypatch.setenv("SID_SET", "official")
    monkeypatch.setenv("JUDGE_AUTOSTART", "0")
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    total, batch_size = 12, 6
    embeddings = tmp_path / "users.npz"
    np.savez(
        embeddings, split=["test"] * total, index=np.arange(total),
        embeddings=np.eye(total), history_items=np.arange(total).reshape(total, 1),
        meta=json.dumps({"category": "Video_Games"}),
    )
    meta = {
        "cache_version": CACHE_VERSION, "category": "Video_Games", "sid_suffix": "",
        "model": "unused", "rollout_n": 2, "sid_length": 3,
        "n_queries": total, "batch_size": batch_size,
    }
    cache = tmp_path / "cache.jsonl"
    with cache.open("w") as handle:
        handle.write(json.dumps({"meta": meta}) + "\n")
        for start in range(0, total, batch_size):
            queries = [query(i, [(SHARED, GT, [GT]), (RARE, GT, [GT])])
                       for i in range(start, start + batch_size)]
            handle.write(json.dumps({"queries": queries}) + "\n")
    cfg = {"data": {"categories": {"games": "Video_Games"}}, "rl": {
        "inter_query_diversity": {"user_embedding_path": str(embeddings)},
    }}
    expected = {}
    requests = []
    labels_by_cot = {
        SHARED: {"relation": "None", "profile": "Single"},
        RARE: {"relation": "Functional", "profile": "Joint"},
    }

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=self)

        async def create(self, *, messages, **kwargs):
            prompt = messages[0]["content"]
            instructions, prompt_input = prompt.rsplit("## Input", 1)
            history = prompt_input.split("<USER_HISTORY>\n", 1)[1].split("\n</USER_HISTORY>", 1)[0]
            cot = prompt_input.split("<COT>\n", 1)[1].split("\n</COT>", 1)[0]
            dimension, = (key for key in labels_by_cot[cot] if f'"{key}":' in instructions)
            key = (history, cot)
            dimension_responses = expected.setdefault(key, {
                "position": {
                    "raw_response": None, "finish_reason": None,
                    "completion_tokens": 0, "label": "Unavailable",
                },
            })
            assert dimension not in dimension_responses
            requests.append(kwargs["model"])
            index = len(requests)
            parsed = dimension != "relation" or not history.endswith("Game 2")
            label = labels_by_cot[cot][dimension] if parsed else None
            raw = f"Reply {index}\n" + (
                json.dumps({dimension: label}) if parsed else '{"relation":'
            )
            reason = "stop" if parsed else "length"
            tokens = None if index % 10 == 0 else (8 if parsed else 32)
            dimension_responses[dimension] = {
                "raw_response": raw, "finish_reason": reason,
                "completion_tokens": tokens, "label": label,
            }
            if parsed:
                await asyncio.sleep(0)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=raw), finish_reason=reason)],
                usage=None if tokens is None else SimpleNamespace(completion_tokens=tokens),
            )

        async def close(self):
            pass

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(
        AsyncOpenAI=FakeClient, DefaultAsyncHttpxClient=SimpleNamespace,
    ))
    out = main([
        "--cache", str(cache), "--diversity", "llmjudge", "--correctness", "rollout-beam",
        "--out", str(tmp_path / "judge.json"),
    ], cfg)
    specific = json.loads(out.read_text())["reward_specific"]
    distribution = specific["score_distribution"]
    assert distribution["submitted_pair_count"] == 120
    assert distribution["parsed_pair_count"] == 100
    assert distribution["fallback_pair_count"] == 20
    assert all(sum(counts.values()) == 100 for counts in distribution["counts"].values())
    assert distribution["counts"]["relation"]["4"] == 100
    assert len(expected) == total * 2
    assert requests == ["Qwen3-8B"] * (total * 2 * 2)
    assert specific["classification_requests"] == {
        "submitted_count": 24, "parsed_count": 22, "fallback_count": 2,
    }
    assert specific["classification_requests_by_dimension"] == {
        "position": {"submitted_count": 0, "parsed_count": 0, "fallback_count": 0},
        "relation": {"submitted_count": 24, "parsed_count": 22, "fallback_count": 2},
        "profile": {"submitted_count": 24, "parsed_count": 24, "fallback_count": 0},
    }
    samples = specific["judge_response_samples"]
    assert len(samples) == len({(sample["a"]["raw_response"], sample["b"]["raw_response"])
                                for sample in samples}) == 100
    responses = [sample[side] for sample in samples for side in ("a", "b")]
    assert {response["finish_reason"] for response in responses} == {"stop", "mixed"}
    assert any(response["completion_tokens"] is None for response in responses)
    reused_failures = Counter(response["raw_response"] for response in responses
                              if response["types"] is None)
    assert len(reused_failures) == 2 and min(reused_failures.values()) > 1
    for sample in samples:
        a, b = sample["a"], sample["b"]
        for response in (a, b):
            observed = response["dimension_responses"]
            assert observed == expected[response["history"], response["cot"]]
            assert json.loads(response["raw_response"]) == {
                dim: value["raw_response"] for dim, value in observed.items()
            }
            labels = {dim: value["label"] for dim, value in observed.items()}
            assert response["types"] == (None if None in labels.values() else labels)
            tokens = [value["completion_tokens"] for value in observed.values()]
            assert response["completion_tokens"] == (None if None in tokens else sum(tokens))
        parsed = a["types"] is not None and b["types"] is not None
        assert sample["parsed"] is parsed
        if not parsed:
            scores = {"position": 2, "relation": 2, "profile": 2}
        elif a["cot"] == b["cot"]:
            scores = {"position": 4, "relation": 4, "profile": 4}
        else:
            scores = {"position": 4, "relation": 4, "profile": 1}
        assert sample["scores"] == scores


def test_mini_probe_scores_sampled_queries_in_full_size_batches(tmp_path, monkeypatch):
    from src.reward.interdiv.llmjudge import LLMJudge, SCORE_KEYS

    monkeypatch.setenv("DATASET", "games")
    monkeypatch.setenv("SID_SET", "official")
    monkeypatch.setenv("JUDGE_AUTOSTART", "0")
    monkeypatch.chdir(tmp_path)
    total, batch_size = 43, 3
    embeddings = tmp_path / "users.npz"
    np.savez(
        embeddings, split=["test"] * total, index=np.arange(total),
        embeddings=np.eye(total), history_items=np.arange(total).reshape(total, 1),
        meta=json.dumps({"category": "Video_Games"}),
    )
    cache = tmp_path / "cache.jsonl"
    meta = {
        "cache_version": CACHE_VERSION, "category": "Video_Games", "sid_suffix": "",
        "model": "unused", "rollout_n": 2, "sid_length": 3,
        "n_queries": total, "batch_size": batch_size,
    }
    queries = [query(i, [(SHARED, GT, [GT])] * 2) for i in range(total)]
    with cache.open("w") as handle:
        handle.write(json.dumps({"meta": meta}) + "\n")
        for start in range(0, total, batch_size):
            handle.write(json.dumps({"queries": queries[start:start + batch_size]}) + "\n")
    cfg = {"data": {"categories": {"games": "Video_Games"}}, "rl": {
        "inter_query_diversity": {"user_embedding_path": str(embeddings)},
    }}

    def judge_pairs(self, pairs):
        self.last_parsed = [True] * len(pairs)
        return [dict.fromkeys(SCORE_KEYS, 4) for _ in pairs]

    monkeypatch.setattr(LLMJudge, "judge_pairs", judge_pairs)
    args = ["--cache", str(cache), "--diversity", "llmjudge", "--correctness", "rollout-beam"]
    out = mini_main(args, cfg)
    report = json.loads(out.read_text())
    assert out.stem.endswith("_llmjudge_mini")
    assert report["meta"]["generation"]["n_queries"] == total
    assert report["meta"]["sampling"] == {"seed": 0, "n_queries": 4}
    assert report["summary"]["n_queries"] == 4
    assert report["summary"]["n_rollouts"] == 8
    specific = report["reward_specific"]
    assert specific["score_distribution"]["submitted_pair_count"] == 12
    assert {row["query"]["index"] for row in specific["neighbor_similarity"]["rollouts"]} == {2, 16, 24}


def test_probe_replays_test_split_with_rollout_beam(tmp_path, monkeypatch):
    monkeypatch.setenv("DATASET", "games")
    monkeypatch.setenv("SID_SET", "official")
    embeddings = tmp_path / "users.npz"
    np.savez(
        embeddings, split=["test", "test"], index=[0, 1],
        embeddings=[[1.0, 0.0], [0.8, 0.6]], history_items=[[0], [1]],
    )
    meta = {
        "cache_version": CACHE_VERSION, "category": "Video_Games", "sid_suffix": "",
        "model": "unused", "rollout_n": 2, "sid_length": 3, "n_queries": 2,
    }
    batch = {"queries": [
        query(0, [(RARE, GT, [GT, MISS]), (SHARED, GT, ["", GT])]),
        query(1, [(SHARED, GT, [GT, MISS]), (SHARED, GT, [GT, MISS])]),
    ]}
    cache = tmp_path / "cache.jsonl"
    cache.write_text(json.dumps({"meta": meta}) + "\n" + json.dumps(batch) + "\n")
    cfg = {
        "data": {"categories": {"games": "Video_Games"}},
        "rl": {
            "reward_kwargs": {},
            "inter_query_diversity": {
                "user_embedding_path": str(embeddings),
                "ngram_n": 2, "top_k_neighbors": 1, "seed": 0,
                "lambda_init": 0.5, "sigma": 1.0, "combine": "mul",
            },
        },
    }
    args = ["--cache", str(cache), "--diversity", "ngram", "--correctness", "rollout-beam"]
    combined = main(args + ["--out", str(tmp_path / "mixed.json")], cfg)
    unigram = main(args + ["--ngram-n", "1", "--out", str(tmp_path / "unigram.json")], cfg)
    ranked = main(
        args + ["--reward-kwargs", "norm=batch_rank", "--out", str(tmp_path / "ranked.json")], cfg
    )
    scaled = main(
        args + ["--reward-kwargs", "norm=batch_minmax", "--out", str(tmp_path / "scaled.json")], cfg
    )
    report = json.loads(combined.read_text())
    assert report["meta"]["diversity"] == "ngram"
    assert report["meta"]["correctness"] == "rollout-beam"
    summary = report["summary"]
    assert summary["diversity"]["rollout_reference_coverage"] == {
        "rate": 1.0, "rollouts_with_reference": 4, "rollouts_with_diagnostics": 4,
    }
    for component, (mean, std, zero_rate, coverage) in {
        "diversity": (0.125, 0.125, 0.5, 1.0),
        "correctness": (3.0, 0.0, 1.0, 0.5),
        "total": (3.125, 0.125, 0.5, 1.0),
    }.items():
        assert summary[component]["within_group_mean"] == pytest.approx(mean)
        assert summary[component]["within_group_std"] == pytest.approx(std)
        assert summary[component]["zero_variance_rate"] == zero_rate
        assert summary[component]["effective_comparison_coverage"]["rate"] == coverage
    rank_stats = {
        "rate": 1, "informative_queries": 1, "informative_pairs": 1,
    }
    assert summary["diversity"]["target_rank_concordance"] == rank_stats
    assert summary["total"]["target_rank_concordance"] == rank_stats
    assert summary["correctness"]["target_rank_concordance"]["rate"] is None
    assert report["reward_specific"]["zero_overlap"] == {
        "rate": 0.25, "zero_overlap_pairs": 1, "compared_pairs": 4,
    }
    assert report["eligible_case_count"] == 4
    rare, shared = report["cases"][:2]
    assert rare["reward"] == 3.5
    assert shared["target_rank"] == 2
    reference = rare["references"][0]
    assert reference["history"] == batch["queries"][1]["history"]
    assert reference["cot"] == SHARED
    assert reference["pair_td"] == 1.0
    assert reference["reward"] == 3.0
    assert json.loads(unigram.read_text())["reward_specific"]["zero_overlap"]["rate"] == 0
    ranked_report = json.loads(ranked.read_text())
    assert ranked_report["meta"]["settings"]["diversity"]["td_norm"] == "batch_rank"
    assert ranked_report["cases"][1]["td"] == 0.0
    assert ranked_report["cases"][1]["td_used"] == pytest.approx(1 / 3)
    scaled_report = json.loads(scaled.read_text())
    assert scaled_report["meta"]["settings"]["diversity"]["td_norm"] == "batch_minmax"
    assert scaled_report["cases"][1]["td_used"] == 0.0


def test_niche_probe_reports_sid_and_sentence_statistics(tmp_path, monkeypatch):
    monkeypatch.setenv("DATASET", "games")
    monkeypatch.setenv("SID_SET", "official")
    popular, rare, outside, fake, second_fake = [f"<a_{i}><b_0><c_0>" for i in range(5)]
    index = tmp_path / "Video_Games.index.json"
    index.write_text(json.dumps({
        str(i): extract_sid_tokens(sid) for i, sid in enumerate([popular, rare, outside, GT])
    }))
    popularity = tmp_path / "popularity.json"
    popularity.write_text(json.dumps(build_popularity(index, Counter({0: 10, 3: 9}), niche_frac=0.5)))
    lexstats = tmp_path / "cot_lexstats.json"
    lexstats.write_text("{}")
    embeddings = tmp_path / "users.npz"
    np.savez(
        embeddings, split=["test"] * 3, index=[0, 1, 2],
        embeddings=np.eye(3), history_items=[[1, 1, 1], [0, 0, 0], [1, 2, 2]],
    )

    niche_sentence = f"One rare example is {rare} with {fake} and {outside}."
    mixed_sentence = f"Compare {outside} with {popular} side by side."
    popular_sentence = f"The popular option here is {popular}."
    repeated_niche_sentence = niche_sentence.replace(" ", "  ")
    all_sentence_types = (
        f"{niche_sentence} {repeated_niche_sentence} {mixed_sentence} {popular_sentence} Only {fake} here."
    )
    queries = [
        query(0, [
            (all_sentence_types, GT, [GT]),
            (f"Observe {rare}.", MISS, [MISS]),
        ]),
        query(1, [(f"Unknown codes {fake} and {second_fake}.", GT, [GT]), (SHARED, GT, [GT])]),
        query(2, [(SHARED, GT, [GT]), (f"{popular_sentence} {mixed_sentence}", GT, [GT])]),
    ]
    queries[1]["rollouts"][1]["solution_str"] = f"<think> Unclosed CoT mentions {outside}"
    meta = {
        "cache_version": CACHE_VERSION, "category": "Video_Games", "sid_suffix": "",
        "model": "unused", "rollout_n": 2, "sid_length": 3, "n_queries": 3,
    }
    cache = tmp_path / "cache.jsonl"
    cache.write_text(json.dumps({"meta": meta}) + "\n" + json.dumps({"queries": queries}) + "\n")
    cfg = {
        "data": {"categories": {"games": "Video_Games"}},
        "rl": {"inter_query_diversity": {
            "user_embedding_path": str(embeddings), "niche_dict_path": str(popularity),
            "niche_lexstats_path": str(lexstats), "niche_summary_method": "tfidf",
        }},
    }
    encoded = []

    def encode(self, texts):
        encoded.extend(texts)
        return np.ones((len(texts), 1))

    monkeypatch.setattr("src.reward.interdiv.niche.BgeSentenceEncoder.encode", encode)
    output = main([
        "--cache", str(cache), "--diversity", "niche", "--correctness", "rollout-beam",
        "--out", str(tmp_path / "niche.json"),
    ], cfg)
    specific = json.loads(output.read_text())["reward_specific"]
    assert specific["n_cots"] == 5
    assert specific["d1"] == pytest.approx({
        "outside_history_niche_sid_count_mean": 1 / 5,
        "outside_history_niche_sid_fraction_mean": 1 / 6,
        "history_niche_item_count_mean": 1,
        "history_without_niche_query_fraction": 1 / 3,
        "hallucinated_sid_count_mean": 3 / 5,
        "hallucinated_sid_fraction_mean": 5 / 16,
        "cots_with_niche_sids": 3,
        "cots_with_complete_sids": 4,
    })
    assert specific["d2"] == pytest.approx({
        "niche_only_sentence_count_mean": 2 / 5,
        "niche_only_sentence_fraction_mean": 4 / 9,
        "popular_only_sentence_count_mean": 2 / 5,
        "popular_only_sentence_fraction_mean": 5 / 18,
        "mixed_sentence_count_mean": 2 / 5,
        "mixed_sentence_fraction_mean": 5 / 18,
        "cots_with_valid_sid_sentences": 3,
        "cots_missing_niche_or_popular_sentence_fraction": 4 / 5,
    })
    assert sorted(encoded) == sorted([niche_sentence, popular_sentence])


@pytest.mark.parametrize(("args", "missing"), [
    (["--diversity", "ngram"], "--correctness"),
    (["--correctness", "rollout-beam"], "--diversity"),
])
def test_probe_requires_both_reward_components(args, missing, capsys):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert f"the following arguments are required: {missing}" in capsys.readouterr().err


@pytest.mark.parametrize(("diversity", "correctness", "invalid_arg", "choices"), [
    ("None", "rollout-beam", "--diversity", ("ngram", "bleu", "llmjudge", "niche", "custom")),
    ("ngram", "None", "--correctness", ("steprule", "rollout-beam", "rollout-beam-div")),
    ("typo", "steprule", "--diversity", ("ngram", "bleu", "llmjudge", "niche", "custom")),
])
def test_probe_lists_legal_values(diversity, correctness, invalid_arg, choices, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--diversity", diversity, "--correctness", correctness])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert f"argument {invalid_arg}: invalid choice" in message
    assert f"(choose from {', '.join(choices)})" in message.replace("'", "")


def test_custom_diversity_is_added_to_selected_correctness(tmp_path):
    entry = tmp_path / "custom.py"
    entry.write_text(
        "def score(solution_strs, **kwargs):\n"
        "    return [{'score': 0.5, 'n_refs': 1} for _ in solution_strs]\n"
    )
    args = SimpleNamespace(
        diversity="custom", correctness="rollout-beam", reward_entry=entry,
        reward_name="score", per_row=False, reward_kwargs=[],
    )
    score, _ = configure_reward({"rl": {}}, "Video_Games", {"sid_length": 3}, args)
    result = score([{
        "data_source": "rec/Video_Games",
        "solution_str": f"{SHARED}</think>\n\n{GT}",
        "ground_truth": GT,
        "extra_info": {"beam_search_results": [GT]},
        "history": [],
    }])
    assert result == [{"base_reward": 3.0, "intrinsic": 0.5, "score": 3.5, "n_refs": 1}]


@pytest.mark.parametrize(("mode", "expected"), [
    ("group_minmax", [0.0, 1.0, 80.0, 100.0, 0.0]),
    ("batch_minmax", [0.0, 0.25, 80.0, 100.0, 1.0]),
    ("batch_rank", [0.0, 0.5, 80.0, 100.0, 1.0]),
])
def test_custom_diversity_normalizes_with_probe_eligibility(tmp_path, mode, expected):
    entry = tmp_path / "custom.py"
    entry.write_text(
        "def score(data_sources, solution_strs, ground_truths, extra_infos):\n"
        "    return [extra['value'] for extra in extra_infos]\n"
    )
    args = SimpleNamespace(
        diversity="custom", correctness="rollout-beam", reward_entry=entry,
        reward_name="score", per_row=False, reward_kwargs=[f"norm={mode}"],
    )
    score, settings = configure_reward({"rl": {}}, "Video_Games", {"sid_length": 3}, args)
    rows = [
        {
            "data_source": "rec/Video_Games", "solution_str": f"{cot}</think>\n\n{sid}",
            "ground_truth": GT, "history": [],
            "extra_info": {
                "split": "test", "index": query_index, "beam_search_results": [GT], "value": value,
            },
        }
        for query_index, cot, sid, value in [
            (0, SHARED, GT, 2.0), (0, RARE, GT, 4.0), (0, "short", GT, 80.0),
            (1, SHARED, MISS, 100.0), (1, RARE, GT, 10.0),
        ]
    ]
    results = score(rows)
    assert settings["diversity"]["td_norm"] == mode
    assert [result["intrinsic"] for result in results] == pytest.approx(expected)
    assert [result["score"] for result in results] == pytest.approx([3 + value for value in expected])


def test_cases_are_bounded_and_keep_only_eligible_candidates():
    all_rows = [(SHARED, GT, [GT])] * 16
    batch = {"queries": [query(i, all_rows) for i in range(8)]}

    def scores(rows):
        result = []
        for i in range(len(rows)):
            reference = 16 if i < 16 else 0
            result.append({
                "score": 0.0, "base_reward": 0.0, "intrinsic": 0.0,
                "cot_ok": i != 0, "success": i != 1,
                "n_refs": int(i != 2), "references": [{"row_index": reference, "td": 0.0}],
            })
        return result

    meta = {"rollout_n": 16, "n_queries": 8, "sid_length": 3}
    first = analyze([batch], meta, scores, "ngram", case_seed=19)
    assert first == analyze([batch], meta, scores, "ngram", case_seed=19)
    assert first["eligible_case_count"] == 125
    sampled = {(c["query"]["index"], c["rollout_index"]) for c in first["cases"]}
    assert len(sampled) == 100
    assert sampled.isdisjoint({(0, 0), (0, 1), (0, 2)})
    assert first["reward_specific"]["zero_overlap"]["compared_pairs"] == 125


def test_ngram_eligible_stats_exclude_invalid_cots_and_empty_groups():
    batch = {"queries": [query(i, [(SHARED, GT, [GT])] * 3) for i in range(3)]}
    values = [
        (True, True, 1, 1.0), (True, True, 1, 0.0), (False, True, 1, 0.0),
        (True, False, 1, 0.0), (True, True, 0, 0.0), (False, True, 0, 0.0),
        (True, True, 1, 0.5), (True, False, 1, 0.0), (False, True, 1, 0.0),
    ]
    results = [
        {
            "score": 3.0 + reward, "base_reward": 3.0, "intrinsic": reward,
            "cot_ok": cot_ok, "success": success, "n_refs": n_refs,
        }
        for success, cot_ok, n_refs, reward in values
    ]
    report = analyze(
        [batch], {"rollout_n": 3, "n_queries": 3, "sid_length": 3},
        lambda rows: results, "ngram", case_seed=0,
    )
    assert report["summary"]["diversity"]["within_group_mean"] == pytest.approx(1 / 6)
    assert report["reward_specific"]["eligible_within_group_mean"] == 0.5
    assert report["reward_specific"]["eligible_within_group_std"] == 0.25
    assert report["reward_specific"]["eligible_queries"] == 2
    assert report["summary"]["diversity"]["rollout_reference_coverage"] == {
        "rate": 7 / 9, "rollouts_with_reference": 7, "rollouts_with_diagnostics": 9,
    }


@pytest.mark.parametrize(("reference_diagnostics", "rate", "with_references", "with_diagnostics"), [
    ([{}, {}], None, 0, 0),
    ([{"n_refs": 1}, {"n_refs": None}], None, 1, 1),
    ([{"n_refs": 0}, {"n_refs": 0}], 0.0, 0, 2),
])
def test_custom_reference_coverage_requires_complete_diagnostics(
    reference_diagnostics, rate, with_references, with_diagnostics,
):
    batch = {"queries": [query(0, [(SHARED, GT, [GT])] * 2)]}
    meta = {"rollout_n": 2, "n_queries": 1, "sid_length": 3}
    results = [
        {"score": 3, "base_reward": 3, "intrinsic": 0, "cot_ok": True, "success": True, **diag}
        for diag in reference_diagnostics
    ]
    report = analyze([batch], meta, lambda rows: results, "custom", case_seed=0)
    assert report["summary"]["diversity"]["rollout_reference_coverage"] == {
        "rate": rate,
        "rollouts_with_reference": with_references,
        "rollouts_with_diagnostics": with_diagnostics,
    }


def test_rollout_generation_keeps_query_order_and_beam_positions():
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            return [9] if text == "</think>" else [8]

        def decode(self, ids, skip_special_tokens):
            assert skip_special_tokens
            return str(ids)

    class Engine:
        def generate(self, inputs, sampling, use_tqdm):
            assert [row["prompt_token_ids"] for row in inputs] == [[1]] * 16 + [[2]] * 16
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[i, 9, 8, 10])])
                    for i in range(len(inputs))]

    def truncate(ids, marker, newlines):
        assert marker == [9] and newlines == {8}
        return ids[:3], True

    def beam_search(engine, tokenizer, prompts, sampling, *, beam_width, depth):
        assert beam_width == 4 and depth == 3
        assert prompts[16] == [2, 16, 9, 8]
        return [f"{BEAM_SEP}\n{GT}"] * len(prompts)

    groups = generate_batch(
        Engine(), Tokenizer(), [[1], [2]], None, 16, 4, 3, truncate, beam_search
    )
    assert [len(group) for group in groups] == [16, 16]
    assert groups[1][0]["solution_str"] == "[16, 9, 8, 10]"
    assert groups[1][0]["beam_search_results"] == ["", GT]
