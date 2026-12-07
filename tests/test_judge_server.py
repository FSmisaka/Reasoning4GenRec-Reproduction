from contextlib import contextmanager
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from src.reward.interdiv import judge_server


def test_stop_server_lets_api_shut_down_its_engine(monkeypatch):
    shutdown = Mock()
    shutdown.server.poll.return_value = None
    shutdown.server.wait.return_value = 0
    monkeypatch.setattr(judge_server.os, "killpg", shutdown.killpg)

    judge_server._stop_server(shutdown.server)

    assert shutdown.mock_calls == [
        call.server.poll(), call.server.terminate(), call.server.wait(timeout=15),
    ]


@pytest.mark.parametrize(("exit_code", "times_out"), [(None, True), (None, False), (1, False)])
def test_stop_server_kills_process_group_when_api_cannot_clean_up(monkeypatch, exit_code, times_out):
    shutdown = Mock()
    shutdown.server.pid = 1234
    shutdown.server.poll.return_value = exit_code
    shutdown.server.wait.return_value = -signal.SIGTERM
    if times_out:
        shutdown.server.wait.side_effect = [subprocess.TimeoutExpired("judge", 15), -signal.SIGKILL]
    monkeypatch.setattr(judge_server.os, "killpg", shutdown.killpg)

    judge_server._stop_server(shutdown.server)

    assert shutdown.mock_calls[-2:] == [call.killpg(1234, signal.SIGKILL), call.server.wait()]


@pytest.mark.parametrize(("profile", "fraction", "context", "slots", "batched_tokens"), [
    ("probe", "0.50000000", "4096", 64, "8192"),
    ("train", "0.17500000", "16384", 16, "8192"),
    ("train-8b", "0.27500000", "4096", 16, "4096"),
])
def test_local_judge_uses_single_gpu_and_cleans_up(
    monkeypatch, tmp_path, profile, fraction, context, slots, batched_tokens,
):
    for name in ("JUDGE_MODEL_PATH", "JUDGE_MEMORY_GIB", "JUDGE_MAX_MODEL_LEN"):
        monkeypatch.delenv(name, raising=False)
    events = []
    server = SimpleNamespace()
    monkeypatch.setattr(judge_server, "_select_gpu", lambda: ("0", 80.0, 81154 / 1024))
    monkeypatch.setattr(judge_server, "_local_port", lambda: 18000)

    def start(command, *, env, start_new_session):
        assert command[command.index("--model") + 1] == str(tmp_path)
        assert command[command.index("--gpu-memory-utilization") + 1] == fraction
        assert command[command.index("--max-model-len") + 1] == context
        assert command[command.index("--max-num-seqs") + 1] == str(slots)
        assert command[command.index("--max-num-batched-tokens") + 1] == batched_tokens
        assert "--disable-uvicorn-access-log" in command
        assert env["CUDA_VISIBLE_DEVICES"] == "0" and env["VLLM_USE_V1"] == "0"
        assert start_new_session
        return server

    def wait(child, url, model):
        assert (child, url, model) == (server, "http://127.0.0.1:18000/v1", "judge")
        events.append("ready")

    monkeypatch.setattr(judge_server.subprocess, "Popen", start)
    monkeypatch.setattr(judge_server, "_wait_for_model", wait)
    monkeypatch.setattr(judge_server, "_stop_server", lambda child: events.append(child))
    monkeypatch.setenv("JUDGE_MODEL_PATH", str(tmp_path / "env-model"))
    with pytest.raises(RuntimeError, match="test caller failure"), judge_server.local_judge(
        profile=profile, model_name="judge", model_path=tmp_path,
    ) as (url, concurrency):
        assert events == ["ready"]
        assert url == "http://127.0.0.1:18000/v1" and concurrency == slots
        raise RuntimeError("test caller failure")
    assert events == ["ready", server]


def test_judge_checkpoint_selection_preserves_model_overrides(monkeypatch, tmp_path):
    actor = tmp_path / "actor"
    default = tmp_path / "Qwen3-8B"
    override = tmp_path / "comparison-judge"
    explicit = tmp_path / "checkpoint path"
    config = {
        "model": {"base_model": actor},
        "rl": {"inter_query_diversity": {"judge_model": "Qwen3-8B", "judge_model_path": default}},
    }
    monkeypatch.delenv("JUDGE_MODEL_PATH", raising=False)
    resolve = judge_server.resolve_judge_model

    assert resolve(config) == ("Qwen3-8B", default)
    assert resolve(config, model_name="Qwen3-1.7B") == ("Qwen3-1.7B", actor)
    assert resolve(config, model_name="custom-alias") == ("custom-alias", default)
    monkeypatch.setenv("JUDGE_MODEL_PATH", str(override))
    assert resolve(config) == ("comparison-judge", override)
    assert resolve(config, model_name="custom-alias", model_path=explicit) == ("custom-alias", explicit)


@pytest.mark.parametrize(("sid_set", "suffix"), [("official", ""), ("own", "_own")])
def test_stage1_judge_checkpoint_uses_dataset_training_output(monkeypatch, tmp_path, sid_set, suffix):
    monkeypatch.setenv("DATASET", "games")
    monkeypatch.setenv("SID_SET", sid_set)
    monkeypatch.delenv("JUDGE_MODEL_PATH", raising=False)
    model = judge_server.STAGE1_JUDGE_MODEL
    config = {
        "data": {"categories": {"games": "Video_Games"}},
        "rl": {"inter_query_diversity": {"judge_model": "Qwen3-8B", "judge_model_path": "../Qwen3-8B"}},
    }
    resolve = judge_server.resolve_judge_model
    assert resolve(config, model_name=model) == (
        model, Path(f"runs/sidreasoner/Video_Games_stage1_sft{suffix}/final_checkpoint"),
    )
    config["training"] = {"sft": {"out": tmp_path / "custom-sft"}}
    assert resolve(config, model_name=model) == (model, tmp_path / "custom-sft" / "final_checkpoint")
    explicit = tmp_path / "manual"
    assert resolve(config, model_name=model, model_path=explicit) == (model, explicit)


@pytest.mark.parametrize(("model_name", "checkpoint_name", "profile"), [
    ("custom-alias", "Qwen3-8B", "train-8b"),
    ("Qwen3-1.7B", "actor", "train"),
    ("SIDReasoner-Stage1", "final_checkpoint", "train"),
])
def test_training_supervisor_wires_ready_judge(monkeypatch, tmp_path, model_name, checkpoint_name, profile):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    checkpoint = tmp_path / checkpoint_name

    @contextmanager
    def serve(**kwargs):
        assert kwargs == {
            "profile": profile, "model_name": model_name, "model_path": checkpoint, "concurrency": 12,
        }
        yield "http://127.0.0.1:18000/v1", 12

    def run(command, *, env, check):
        assert command == [
            "python", "-m", "verl.trainer.main_ppo",
            "+custom_reward_function.reward_kwargs.judge_base_url=http://127.0.0.1:18000/v1",
            "+custom_reward_function.reward_kwargs.judge_concurrency=12",
        ]
        assert env["CUDA_VISIBLE_DEVICES"] == "0" and env["VLLM_USE_V1"] == "0"
        assert not check
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(judge_server, "local_judge", serve)
    monkeypatch.setattr(judge_server.subprocess, "run", run)
    assert judge_server.main([
        "--model-name", model_name, "--model-path", str(checkpoint), "--concurrency", "12",
        "--", "python", "-m", "verl.trainer.main_ppo",
    ]) == 3
