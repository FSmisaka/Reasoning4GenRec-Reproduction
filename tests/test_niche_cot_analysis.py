import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.analysis.sidreasoner_niche_cot import EvalQuery, align_records, main
from src.data.sidreasoner_niche_preprocess import build_popularity
from src.reward.sid_rewards.base import extract_sid_tokens


def sid(i):
    return f"<a_{i}><b_{i}><c_{i}>"


@pytest.mark.parametrize("variant", [
    "think_rolloutbeam_unigram_group_minmax",
    "think_rolloutbeam_niche/nested",
])
def test_niche_cot_analysis_exports_all_available_eligible_neighbor_rollouts(tmp_path, monkeypatch, variant):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATASET", raising=False)
    root = Path("data")
    index = root / "index/Video_Games.index.json"
    index.parent.mkdir(parents=True)
    prefix_hit = "<a_7><b_10><c_10>"
    index.write_text(json.dumps({
        str(i): extract_sid_tokens(value)
        for i, value in enumerate([*(sid(i) for i in range(10)), prefix_hit])
    }))
    popularity = root / "niche/Video_Games/popularity.json"
    popularity.parent.mkdir(parents=True)
    popularity.write_text(json.dumps(build_popularity(index, Counter({0: 100}), niche_frac=0.9)))
    test_csv = root / "test/Video_Games_5_2016-10-2018-11.csv"
    test_csv.parent.mkdir()
    with test_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "history_item_sid", "item_sid"])
        for i, user in enumerate(["A", "A", "B", "C", "D"]):
            writer.writerow([user, repr([sid(i)]), sid(i + 5)])

    # Neighbor order for row 0 before filtering: same user, B, C, D.
    embeddings = root / "item_embeddings.npy"
    np.save(embeddings, [[1, 0], [1, 0.05], [1, 0.4], [1, 0.8], [1, 1.2]])
    cfg = {
        "data": {"root": str(root), "categories": {"games": "Video_Games"}},
        "rl": {"inter_query_diversity": {
            "user_encoder_type": "bge_mean",
            "bge_item_embeddings": str(embeddings),
            "top_k_neighbors": 2,
            "success_mode": "prefix",
        }},
    }
    popular = f"The mainstream game {sid(0)} serves as a baseline."
    niche = f"The niche game {sid(2)} stands out alongside {sid(77)}."
    mixed = f"Compare both games {sid(0)} and {sid(2)} directly."
    raw_cot = f"<think>{popular} {niche} {mixed} Only an unknown SID {sid(77)}. Final comparison."

    first = Path("results/sidreasoner/Games") / variant / "step_100.json"
    second = first.with_name("step_100_seed43.json")
    first.parent.mkdir(parents=True)
    rows = [
        {"history_str": sid(i), "output": sid(i + 5), "predict": [sid(i + 5)], "close_found": True,
         "cot": f"One useful reference mentions the game {sid(i)}. Summary for query {i}."}
        for i in range(5)
    ]
    rows[0]["cot"] = raw_cot
    rows[2]["predict"] = [prefix_hit]
    rows[3]["predict"] = [sid(0), sid(8)]  # A hit at beam rank 2 does not qualify the CoT.
    first.write_text(json.dumps(rows))
    second_rows = [dict(row) for row in rows]
    second_rows[2]["cot"] = f"A second useful reference mentions the game {sid(2)}. Another summary."
    del second_rows[3]["close_found"]
    second_rows[3]["predict"] = [sid(8)]
    second_rows[1]["close_found"] = False
    second.write_text(json.dumps({"records": [second_rows[i] for i in [2, 4, 0, 3, 1]]}))

    out = main([str(first), str(second)], cfg)
    assert out == Path("results/cot_inspection/Games") / variant / "step_100.json"
    report = json.loads(out.read_text())
    assert report["meta"]["n_queries"] == 5
    assert report["meta"]["n_rollouts"] == 10
    assert report["meta"]["n_rollouts_without_close_found"] == 1
    current = report["rollouts"][0]
    assert current["cot"] == raw_cot
    assert current["summary"] == "Final comparison."
    assert current["niche_sentences"] == [niche]
    assert current["popular_sentences"] == [popular]
    assert current["mixed_sentences"] == [mixed]
    assert [neighbor["query_index"] for neighbor in current["neighbors"]] == [2]
    refs = current["neighbors"][0]["rollouts"]
    assert [(r["source_index"], r["row_index"]) for r in refs] == [(0, 2), (1, 0)]
    assert [r["summary"] for r in refs] == ["Summary for query 2.", "Another summary."]
    assert all(r["cot_ok"] and r["success"] for r in refs)
    unknown = next(r for r in report["rollouts"] if r["query_index"] == 3 and r["source_index"] == 1)
    assert unknown["cot_ok"] is None


def test_duplicate_query_signatures_require_full_csv_order():
    queries = [EvalQuery((sid(1),), sid(2), user) for user in ("a", "b")]
    row = {"history_str": sid(1), "output": sid(2)}
    assert align_records(Path("step_100.json"), [row, row], queries) == [0, 1]
    with pytest.raises(ValueError, match="匹配到 2 条 query"):
        align_records(Path("step_100.json"), [row], queries)
