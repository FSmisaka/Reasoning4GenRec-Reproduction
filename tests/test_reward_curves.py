"""Stage 3 reward 组成曲线单测(src/eval/sidreasoner_reward_curves.py)。

用临时 JSONL 验证相对路径、字段别名和出图。需 matplotlib。
"""

import json
import sys
from pathlib import Path

import pytest

R4GR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R4GR_ROOT))

from src.eval import sidreasoner_reward_curves as curves  # noqa: E402
from src.eval.sidreasoner_reward_curves import (  # noqa: E402
    KEY_ALIASES,
    SUPPORTED_KEYS,
    load_metrics,
    plot_reward_curves,
    series_points,
)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture()
def fake_logs(tmp_path):
    """伪造两个日志，分别使用新键和旧字段。"""
    logs = tmp_path / "logs"

    def row(step, mean, mx, mn, new_keys):
        rec = {"step": step, "lambda": 0.2}
        if new_keys:
            rec.update({
                "critic/correctness_rewards/mean": mean,
                "critic/correctness_rewards/max": mx,
                "critic/correctness_rewards/min": mn,
                "critic/diversity_rewards/mean": mean / 10,
                "critic/diversity_rewards/max": mx / 10,
                "critic/diversity_rewards/min": 0.0,
                "critic/total_rewards/mean": mean * 1.1,
                "critic/total_rewards/max": mx * 1.1,
                "critic/total_rewards/min": mn,
            })
        else:
            rec.update({
                "base_reward_mean": mean,
                "intrinsic_mean": mean / 10,
                "augmented_reward_mean": mean * 1.1,
            })
        return rec

    _write_jsonl(
        logs / "runs/ngram.jsonl",
        [row(s, 0.1 + 0.01 * s, 1.1, 0.0, True) for s in (1, 2, 3, 4, 5)],
    )
    _write_jsonl(
        logs / "bleu.jsonl",
        [row(s, 0.2 + 0.01 * s, 1.1, 0.0, False) for s in (1, 2, 3)],
    )
    return logs


def test_load_metrics_sorts_and_skips_bad_lines(fake_logs):
    p = fake_logs / "tmp_mixed.jsonl"
    _write_jsonl(p, [{"step": 3, "x": 1}, "not json", {"step": 1, "x": 0}])
    recs = load_metrics(str(p))
    assert [r["step"] for r in recs] == [1, 3]


def test_series_points_new_keys_and_legacy_alias(fake_logs):
    ngram = load_metrics(fake_logs / "runs/ngram.jsonl")
    pts = series_points(ngram, "critic/correctness_rewards/max")
    assert [v for _, v in pts] == [1.1] * 5
    # 旧字段文件: mean 经别名回退可得, max 无别名 -> 空序列
    bleu = load_metrics(fake_logs / "bleu.jsonl")
    assert len(series_points(bleu, "critic/correctness_rewards/mean")) == 3
    assert series_points(bleu, "critic/correctness_rewards/max") == []
    with pytest.raises(ValueError):
        series_points(bleu, "bogus/key")


def test_reward_component_keys_are_supported():
    assert {
        f"critic/{component}_rewards/{statistic}"
        for component in ("correctness", "diversity", "total")
        for statistic in ("mean", "max", "min")
    } <= set(SUPPORTED_KEYS)
    assert set(KEY_ALIASES) == {
        "critic/correctness_rewards/mean",
        "critic/diversity_rewards/mean",
        "critic/total_rewards/mean",
    }


@pytest.mark.parametrize("override", [None, "logs/bleu.jsonl"])
def test_plot_reads_explicit_paths(fake_logs, tmp_path, monkeypatch, capsys, override):
    series = [
        {"label": "Correctness (n-gram)", "metrics": "logs/runs/ngram.jsonl",
         "key": "critic/correctness_rewards/mean"},
        {"label": "Correctness (BLEU, legacy)", "metrics": "logs/bleu.jsonl",
         "key": "critic/correctness_rewards/mean"},
    ]
    monkeypatch.setattr(curves, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(curves, "DEFAULT_SERIES", series)
    monkeypatch.chdir(fake_logs)
    configured = fake_logs / "current-experiment.jsonl"
    _write_jsonl(configured, [{"step": 900, "base_reward_mean": 0.5}])
    output_dir = tmp_path / "figures"
    monkeypatch.setattr(curves, "artifact_paths",
                        lambda *_: {"metrics_path": configured, "figures_dir": output_dir})

    got = plot_reward_curves(metrics_path=override)

    out = output_dir / "rewards.png"
    assert got == str(out) and out.stat().st_size > 0
    drawn = capsys.readouterr().out
    assert drawn.count("[bleu.jsonl] ") == (2 if override else 1)
    assert ("[ngram.jsonl] " in drawn) == (override is None)
    assert "current-experiment.jsonl" not in drawn


def test_plot_reward_curves_no_data_raises(tmp_path):
    with pytest.raises(SystemExit):
        plot_reward_curves(series=[{"label": "x", "metrics": tmp_path / "missing.jsonl",
                                    "key": "critic/total_rewards/mean"}],
                           out_path=str(tmp_path / "none.png"))
