"""回归检查 Stage 3 实验路径隔离及 tmux 启动确认。"""

import copy
import os
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from config.sidreasoner import CONFIG
from src.train.sidreasoner_artifacts import artifact_paths


REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def experiment(tmp_path):
    cfg = copy.deepcopy(CONFIG)
    artifacts = cfg["rl"]["artifacts"]
    for key, template in artifacts.items():
        if key != "experiment":
            artifacts[key] = str(tmp_path / "artifact outputs" / template)
    artifacts["experiment"] = "ngram_n1_batch_minmax"
    cfg["rl"]["inter_query_diversity"].update(ngram_n=1, td_norm="batch_minmax")
    return cfg


def test_experiment_paths_are_isolated(experiment):
    results = []
    for mode in ("batch_minmax", "batch_rank", "group_minmax"):
        experiment["rl"]["artifacts"]["experiment"] = f"ngram_n1_{mode}"
        results.append(artifact_paths(experiment, "games"))
    for key in results[0]:
        assert len({paths[key] for paths in results}) == len(results), key
    assert results[0]["metrics_path"].parent == results[0]["train_log"].parent


def test_tmux_starts_only_after_y_and_uses_confirmed_snapshot(tmp_path, experiment):
    config_file = tmp_path / "experiment.py"
    config_file.write_text(f"CONFIG = {experiment!r}\n", encoding="utf-8")
    tmux_capture = tmp_path / "tmux_arguments.txt"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_tmux = fake_bin / "tmux"
    fake_tmux.write_text(
        '#!/bin/bash\ncase "$1" in\n'
        '  has-session) test -f "$TMUX_CAPTURE" ;;\n'
        '  new-session) printf "%s\\n" "$@" > "$TMUX_CAPTURE" ;;\n'
        'esac\n',
        encoding="utf-8",
    )
    fake_tmux.chmod(0o755)
    fake_sleep = fake_bin / "sleep"
    fake_sleep.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    fake_sleep.chmod(0o755)

    env = {
        **os.environ,
        "CONFIG_SNAPSHOT_SIDREASONER": str(config_file),
        "SIDREASONER_ARTIFACTS_CONFIRMED": "",
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "PY": sys.executable,
        "TMUX_CAPTURE": str(tmux_capture),
    }
    cmd = ["bash", "scripts/run_in_tmux.sh", "games-sidreasoner-rl-beam-ngram", "train-n1"]
    paths = artifact_paths(experiment, "games")
    for reply in ("n\n", ""):
        rejected = subprocess.run(cmd, cwd=REPO, env=env, input=reply, text=True, capture_output=True)
        assert rejected.returncode != 0
        assert all(str(path) in rejected.stderr for path in paths.values())
        assert not tmux_capture.exists()
        assert not paths["snapshot_dir"].exists()

    accepted = subprocess.run(cmd, cwd=REPO, env=env, input="y\n", text=True, capture_output=True)
    assert accepted.returncode == 0, accepted.stderr
    args = tmux_capture.read_text(encoding="utf-8").splitlines()
    assert args[:4] == ["new-session", "-d", "-s", "train-n1"]
    inner = shlex.split(args[4])
    saved = next(Path(arg.split("=", 1)[1]) for arg in inner if arg.startswith("CONFIG_SNAPSHOT_SIDREASONER="))
    assert f"SIDREASONER_ARTIFACTS_CONFIRMED={saved}" in inner
    assert inner[-1] == str(paths["tmux_log_dir"] / "train-n1.log")
    assert saved.parent == paths["snapshot_dir"]
    config_file.write_text("CONFIG = {}\n", encoding="utf-8")
    assert runpy.run_path(str(saved))["CONFIG"] == experiment


def test_readme_merge_selectors_override_active_experiment(tmp_path, experiment):
    # 在隔离目录运行真实 Makefile 和路径选择，只替换最终的 FSDP 合并器。
    for entry in ("Makefile", "scripts", "src", "config"):
        (tmp_path / entry).symlink_to(REPO / entry)
    snapshot = tmp_path / "active.py"
    snapshot.write_text(f"CONFIG = {experiment!r}\n")
    runner = tmp_path / "python"
    runner.write_text(
        '#!/bin/bash\nif [[ "$1" == scripts/sidreasoner/merge_ckpt.py ]]; then\n'
        '  mkdir -p "$5"\nelse\n  exec "$REAL_PYTHON" "$@"\nfi\n'
    )
    runner.chmod(0o755)
    env = {**os.environ, "REAL_PYTHON": sys.executable, "SID_SET": "official",
           "CONFIG_SNAPSHOT_SIDREASONER": str(snapshot)}
    checkpoint_dir = tmp_path / "checkpoints" / "RecRL_Reasoning"
    suffixes = ("_rolloutbeam", "_rolloutbeam_div", "_steprule_bleu", "_steprule_ngram",
                "_rolloutbeam_bleu", "_rolloutbeam_ngram", "_rolloutbeam_llmjudge", "_rolloutbeam_niche")
    cases = [(checkpoint_dir / f"Video_Games_stage3_rl_Qwen3-1.7B{suffix}", [f"RL_SUFFIX={suffix}"])
             for suffix in suffixes]
    custom = tmp_path / "custom root"
    cases.append((custom, [f"CKPT_ROOT={custom}", "RL_SUFFIX=_ignored"]))
    for root, selectors in cases:
        step = root / "global_step_100"
        (step / "actor").mkdir(parents=True)
        result = subprocess.run(
            ["make", "games-sidreasoner-merge", "CUDA_VISIBLE_DEVICES=0", f"PY={runner}", *selectors],
            cwd=tmp_path, env=env, input="", text=True, capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        assert (step / "actor_merged").is_dir()
    assert not artifact_paths(experiment, "games")["merged_dir"].exists()
