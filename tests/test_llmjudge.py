"""LLM-Judge CoT 相似度 scorer 单测(不依赖网络 / vLLM 服务)。"""

import asyncio
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

R4GR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R4GR_ROOT))

from src.reward.interdiv.llmjudge import (  # noqa: E402
    BLOCK_SEP,
    HistoryLookup,
    LLMJudge,
    judge_position,
    parse_type,
    render_block,
    split_block,
)
from src.reward.interdiv.judge_scoring import TYPE_LABELS, score_type_pair  # noqa: E402
from src.reward.interdiv.reward import InterQueryDiversityAddon  # noqa: E402

SCORE_KEYS = ("position", "relation", "profile")
GT = "<a_1><b_2><c_3>"
LATEST = "<a_4><b_5><c_6>"
OTHER = "<a_7><b_8><c_9>"
TYPES = {"position": "Both", "relation": "None", "profile": "Single"}
OTHER_TYPES = {"position": "Latest only", "relation": "Functional", "profile": "Joint"}


@pytest.mark.parametrize(("dimension", "a_type", "b_type", "score"), [
    ("position", "Latest only", "Earlier only", 0),
    ("position", "Both", "Earlier only", 2),
    ("position", "Latest only", "Unavailable", 4),
    ("relation", "Functional", "Commonality", 0),
    ("relation", "Commonality", "Contrast", 1),
    ("relation", "Temporal", "Contrast", 2),
    ("relation", "None", "Functional", 4),
    ("profile", "Single", "Parallel", 1),
    ("profile", "Parallel", "Joint", 2),
    ("profile", "Single", "Single", 4),
    ("profile", "None", "Single", 4),
    ("coverage", "Both", "Both", 2),
    ("profile", "Commonality", "None", 2),
    ("relation", None, "None", 2),
    ("position", [], "Both", 2),
])
def test_score_type_pair(dimension, a_type, b_type, score):
    assert score_type_pair(dimension, a_type, b_type) == score
    assert score_type_pair(dimension, b_type, a_type) == score


@pytest.mark.parametrize(("dimension", "label"), TYPES.items())
def test_parse_type_accepts_bare_and_fenced_json(dimension, label):
    reply = json.dumps({dimension: label})
    assert parse_type(reply, dimension) == label
    assert parse_type(f"```json\n{reply}\n```", dimension) == label


def test_parse_type_prefers_final_classification_object():
    assert parse_type('Draft {"profile":"Single"}\n{"profile":"Joint"}', "profile") == "Joint"
    assert parse_type('Draft {"profile":"Single"}\n{"relation":"None"}', "profile") is None


@pytest.mark.parametrize("fields", [
    {"preferences": ["story", "cooperation"], "integration_evidence": None, "profile": "Parallel"},
    {"integration_evidence": "Players shape the story together.", "profile": "Joint",
     "preferences": ["story", "cooperation"]},
    {"profile": "None", "preferences": [], "integration_evidence": None},
])
def test_parse_type_reads_profile_with_evidence(fields):
    reply = json.dumps(fields)
    assert parse_type(reply, "profile") == fields["profile"]
    assert parse_type(f"```json\n{reply}\n```", "profile") == fields["profile"]


@pytest.mark.parametrize("output", [
    '',
    '{"profile": 2}',
    json.dumps(TYPES)[:-1],
    json.dumps(TYPES),
    '{"relation": "None"}',
    '{"profile": "Joint", "score": 4}',
    '{"profile": "Commonality"}',
    '{"preferences": [], "integration_evidence": null}',
    '{"preferences": [], "integration_evidence": null, "profile": "Commonality"}',
    '{"profile": null}',
    '{"profile": {"a_type": "Joint", "b_type": "Single"}}',
])
def test_parse_type_requires_a_valid_label_for_the_requested_dimension(output):
    assert parse_type(output, "profile") is None


def test_block_round_trip():
    lines = ["<a_1><b_1><c_1> - Game One", "<a_2><b_2><c_2> - Game Two"]
    block = render_block(lines, "the user likes racing")
    history, cot = split_block(block)
    assert history.splitlines() == lines
    assert cot == "the user likes racing"
    assert BLOCK_SEP in block


@pytest.mark.parametrize(("history", "cot", "expected"), [
    ("", GT, "Unavailable"),
    (GT, GT, "Unavailable"),
    (f"{GT}\n{GT}", GT, "Unavailable"),
    (f"{GT}\n{LATEST}", OTHER, "Unavailable"),
    (f"{GT} - First game\n{LATEST} - Last game", "First game <a_1><b_2>", "Unavailable"),
    (f"{GT}\n{LATEST}", f"{GT} {OTHER}", "Earlier only"),
    (f"{GT}\n{LATEST}", f"Recommend {LATEST}", "Latest only"),
    (f"{LATEST}\n{GT}\n{LATEST}", LATEST, "Latest only"),
    (f"{LATEST}\n{GT}\n{LATEST}", GT, "Earlier only"),
    (f"{GT}\n{LATEST}", f"{GT} {LATEST}", "Both"),
    (f"{GT} - Title mentions {OTHER}\n{LATEST} - Latest", OTHER, "Unavailable"),
])
def test_judge_position_matches_distinct_history_sids(history, cot, expected):
    assert judge_position(history, cot) == expected


@pytest.mark.parametrize("dimension", ("relation", "profile"))
def test_prompt_examples_cover_labels_and_have_one_live_input(dimension):
    template = LLMJudge().templates[dimension]
    examples, after = template.split("## Examples", 1)[1].split("## Output", 1)
    output, live_input = after.split("## Input", 1)
    replies = re.findall(r"^\{.*\}$", examples, re.MULTILINE)
    assert {parse_type(reply, dimension) for reply in replies} == set(TYPE_LABELS[dimension])
    assert re.search(rf'`{dimension}`|"{dimension}"\s*:', output)
    assert "score" not in output.lower()
    assert template.count("{{history}}") == live_input.count("{{history}}") == 1
    assert template.count("{{cot}}") == live_input.count("{{cot}}") == 1


def test_history_lookup_from_csv(tmp_path):
    df = pd.DataFrame(
        [
            {
                "history_item_sid": "['<a_1><b_2><c_3>', '<a_4><b_5><c_6>']",
                "history_item_title": "['Game One', 'Game Two']",
            }
        ]
    )
    split_dir = tmp_path / "train"
    split_dir.mkdir()
    df.to_csv(split_dir / "X_5_2016-10-2018-11.csv", index=False)
    lookup = HistoryLookup(str(tmp_path), "X")
    assert lookup.lines("train", 0) == [
        "<a_1><b_2><c_3> - Game One",
        "<a_4><b_5><c_6> - Game Two",
    ]


def test_judge_similarity_and_diversity_from_scores():
    judge = LLMJudge()
    a = render_block(["<a_1><b_1><c_1> - A"], "cot a")
    b = render_block(["<a_2><b_2><c_2> - B"], "cot b")
    judge.judge_pairs = lambda pairs: [{k: 4 for k in SCORE_KEYS} for _ in pairs]
    assert judge.similarity(a, b) == pytest.approx(1.0)
    assert judge.diversity(a, b) == pytest.approx(0.0)
    judge.judge_pairs = lambda pairs: [dict(zip(SCORE_KEYS, (4, 1, 2))) for _ in pairs]
    assert judge.similarity(a, b) == pytest.approx(7 / 12)
    assert judge.diversity(a, b) == pytest.approx(5 / 12)
    assert judge.diversities(a, [b, b]) == pytest.approx([5 / 12, 5 / 12])


@pytest.mark.parametrize(("base_url", "local", "model"), [
    ("http://127.0.0.1:52073/v1", True, "Qwen3-8B"),
    ("http://localhost:8000/v1", True, "Qwen3-1.7B"),
    ("http://[::1]:8000/v1", True, "SIDReasoner-Stage1"),
    ("https://judge.example/v1", False, "Qwen3-8B"),
])
def test_judge_scores_types_and_falls_back_on_invalid_labels(monkeypatch, base_url, local, model):
    scores = dict(zip(SCORE_KEYS, (2, 4, 1)))
    fallback = dict.fromkeys(SCORE_KEYS, 2)
    requests = []
    pending = 0
    peak_pending = 0
    replies = {
        "First game": TYPES,
        "Other game": OTHER_TYPES,
        "Invalid label game": {**TYPES, "profile": "Unknown"},
    }

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["base_url"] == base_url
            if local:
                assert kwargs["http_client"].trust_env is False
            else:
                assert "http_client" not in kwargs
            self.chat = SimpleNamespace(completions=self)

        async def create(self, **request):
            nonlocal pending, peak_pending
            assert request["model"] == model
            prompt = request["messages"][0]["content"]
            instructions, live_input = prompt.rsplit("## Input", 1)
            assert live_input.count("<USER_HISTORY>") == live_input.count("<COT>") == 1
            dimension, = (dim for dim in SCORE_KEYS if f'"{dim}":' in instructions)
            game = next(game for game in replies if f"- {game}\n" in live_input)
            requests.append((game, dimension))
            pending += 1
            peak_pending = max(pending, peak_pending)
            await asyncio.sleep(0)
            pending -= 1
            payload = {dimension: replies[game][dimension]}
            if dimension == "profile":
                payload = {"preferences": ["story"], "integration_evidence": None, **payload}
            choice = SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload)),
                finish_reason="stop",
            )
            return SimpleNamespace(choices=[choice], usage=SimpleNamespace(completion_tokens=29))

        async def close(self):
            pass

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(
        AsyncOpenAI=FakeClient, DefaultAsyncHttpxClient=SimpleNamespace,
    ))
    judge = LLMJudge(base_url=base_url, model=model, concurrency=2)
    cot = f"The user tried {GT} and {LATEST}."
    a = render_block([GT, f"{LATEST} - First game"], cot)
    b = render_block([OTHER, f"{LATEST} - Other game"], cot)
    c = render_block([GT, f"{LATEST} - Invalid label game"], cot)
    pairs = [(a, b), (a, c), (b, a), (a, b), (c, b)]
    observed = []
    judge.response_observer = lambda *args: observed.append(args)

    assert judge.similarities(pairs) == pytest.approx([7 / 12, 0.5, 7 / 12, 7 / 12, 0.5])
    assert judge.last_scores == [scores, fallback, scores, scores, fallback]
    assert judge.last_parsed == [True, False, True, True, False]
    assert sorted(requests) == sorted((game, dim) for game in replies for dim in ("relation", "profile"))
    assert peak_pending == 2
    assert judge.n_calls == 3
    assert judge.n_fallback == 1
    assert judge.dimension_counts == {
        "position": {"submitted_count": 0, "parsed_count": 0, "fallback_count": 0},
        "relation": {"submitted_count": 3, "parsed_count": 3, "fallback_count": 0},
        "profile": {"submitted_count": 3, "parsed_count": 2, "fallback_count": 1},
    }
    _, a_reply, b_reply, _ = observed[0]
    assert observed[1][1] is a_reply
    assert observed[2][1] is b_reply
    assert observed[1][2].types is None
    assert observed[1][2].dimension_responses["position"].label == "Both"
    assert observed[1][2].dimension_responses["position"].raw_response is None
    assert observed[1][2].dimension_responses["profile"].label is None
    assert a_reply.types == TYPES
    assert json.loads(a_reply.raw_response) == {
        dim: response.raw_response for dim, response in a_reply.dimension_responses.items()
    }
    assert (a_reply.finish_reason, a_reply.completion_tokens) == ("stop", 58)

    assert judge.similarities([]) == []
    assert judge.last_parsed == judge.last_scores == []
    assert judge.n_calls == 3


def _resp(cot, answer):
    return f"<think>\n{cot}\n</think>\n\n{answer}"


@pytest.mark.parametrize(("mode", "expected"), [("none", [0.3, 0.6]), ("batch_minmax", [0.0, 1.0])])
def test_addon_llmjudge_uses_history_blocks(tmp_path, monkeypatch, mode, expected):
    n_q, g = 2, 2
    emb = np.eye(n_q, 8, dtype=np.float32)
    path = tmp_path / "user_emb.npz"
    np.savez(
        path,
        split=np.asarray(["train"] * n_q),
        index=np.arange(n_q, dtype=np.int64),
        embeddings=emb,
        history_items=np.asarray([np.arange(3), np.arange(3, 6)], dtype=object),
        meta=np.asarray(
            json.dumps({"category": "X", "data_dir": str(tmp_path / "rec_reasoning_verl" / "X")})
        ),
    )

    captured = {}

    class FakeJudge:
        def __init__(self, *a, **kw):
            self.n_calls = 0
            self.n_fallback = 0

        def similarities(self, pairs):
            captured["pairs"] = pairs
            return [0.7 if "reasoning about user 0" in a else 0.4 for a, _ in pairs]

    class FakeHistory:
        def __init__(self, *a, **kw):
            pass

        def lines(self, split, index):
            return [f"<a_{index}><b_0><c_0> - item {index}"]

    monkeypatch.setattr("src.reward.interdiv.reward.LLMJudge", FakeJudge)
    monkeypatch.setattr("src.reward.interdiv.reward.HistoryLookup", FakeHistory)

    addon = InterQueryDiversityAddon(
        user_embedding_path=str(path),
        similarity="llmjudge",
        top_k_neighbors=1,
        lambda_init=1.0,
        sigma=1.0,
        td_norm=mode,
        metrics_path=str(tmp_path / "metrics.jsonl"),
    )
    rows = []
    for qi in range(n_q):
        for gi in range(g):
            ok = gi == 0
            rows.append(
                {
                    "data_source": "rec/test",
                    "solution_str": _resp(f"reasoning about user {qi} take {gi}", GT if ok else "<a_9><b_9><c_9>"),
                    "ground_truth": GT,
                    "extra_info": {"split": "train", "index": qi},
                }
            )
    out = addon.compute_batch(rows, [0.5] * len(rows))

    pairs = captured["pairs"]
    assert pairs and all(BLOCK_SEP in a and BLOCK_SEP in b for a, b in pairs)
    assert any("reasoning about user" in a for a, _ in pairs)
    assert all("- item " in b for _, b in pairs)
    assert out[0]["n_refs"] == 1
    assert out[0]["td"] == pytest.approx(0.3)
    assert [out[i]["intrinsic"] for i in (0, 2)] == pytest.approx(expected)
    assert out[1]["intrinsic"] == 0.0  # 失败 rollout 不发放
