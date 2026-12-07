"""Run a local vLLM Judge alongside a single-GPU probe or Stage 3 trainer."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from config import load_config

DEFAULT_JUDGE_URL = "http://localhost:8000/v1"
STAGE1_JUDGE_MODEL = "SIDReasoner-Stage1"
# GiB budget, maximum context, concurrent sequences, batched tokens.
_PROFILES = {
    "probe": (40.0, 4096, 64, 8192),
    "train": (14.0, 16384, 16, 8192),
    "train-8b": (22.0, 4096, 16, 4096),
}


def stage1_judge_checkpoint(config, *, category, suffix):
    sft_out = config.get("training", {}).get("sft", {}).get("out")
    output_dir = Path(sft_out or f"runs/sidreasoner/{category}_stage1_sft{suffix}")
    return output_dir.expanduser() / "final_checkpoint"


def resolve_judge_model(config, *, model_name=None, model_path=None):
    """Choose the served alias and local checkpoint independently of the actor."""
    checkpoint = model_path or os.environ.get("JUDGE_MODEL_PATH")
    if checkpoint:
        path = Path(checkpoint).expanduser()
        return model_name or path.name or path.resolve().name, path

    judge_config = config["rl"].get("inter_query_diversity", {})
    configured_name = judge_config.get("judge_model", "Qwen3-1.7B")
    model_name = model_name or configured_name
    if model_name == STAGE1_JUDGE_MODEL:
        from src.data.sid_switch import sid_suffix
        from src.train.common import resolve_category

        data = config["data"]
        return model_name, stage1_judge_checkpoint(
            config, category=resolve_category(data), suffix=sid_suffix(data),
        )
    checkpoint = judge_config.get("judge_model_path")
    if not checkpoint or (model_name == "Qwen3-1.7B" and model_name != configured_name):
        checkpoint = config["model"]["base_model"]
    return model_name, Path(checkpoint).expanduser()


def training_profile(model_name, model_path):
    if "Qwen3-8B" in (model_name, model_path.name, model_path.resolve().name):
        return "train-8b"
    return "train"


def _select_gpu():
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if "," in selected or selected == "-1":
        raise ValueError("本机 Judge 需要一张可见 GPU，请设置 CUDA_VISIBLE_DEVICES。")
    command = [
        "nvidia-smi", "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits",
    ]
    if selected:
        command.append(f"--id={selected}")
    try:
        listing = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=10)
        cards = [line.split(",") for line in listing.splitlines() if line.strip()]
        index, total, free = max(cards, key=lambda card: int(card[2]))
        return selected or index.strip(), int(total) / 1024, int(free) / 1024
    except (OSError, subprocess.SubprocessError, IndexError, ValueError) as exc:
        raise RuntimeError("无法读取单卡显存，请在 CUDA 节点确认 nvidia-smi 和显卡选择。") from exc


def _local_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return handle.getsockname()[1]


def _wait_for_model(server, base_url, model_name):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM Judge 启动失败（退出码 {server.returncode}），请查看上方日志。")
        try:
            with opener.open(f"{base_url}/models", timeout=2) as response:
                models = json.load(response).get("data", [])
            if any(model.get("id") == model_name for model in models):
                return
        except (URLError, OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"vLLM Judge 在 300 秒内未就绪（{base_url}），请查看上方日志。")


def _stop_server(server):
    # Let vLLM's API process stop its engine. Signalling the whole group first
    # can deliver a second SIGTERM while the engine is running exit callbacks.
    if server.poll() is None:
        server.terminate()
        try:
            if server.wait(timeout=15) == 0:
                return
        except subprocess.TimeoutExpired:
            pass

    # The API may have exited before cleaning up its workers.
    try:
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    server.wait()


@contextmanager
def local_judge(*, profile, model_name, concurrency=None, model_path=None):
    """Yield the managed Judge URL and request concurrency until the caller finishes."""
    budget, context, default_concurrency, batched_tokens = _PROFILES[profile]
    _, checkpoint = resolve_judge_model(
        load_config("sidreasoner"), model_name=model_name, model_path=model_path,
    )
    path = checkpoint.resolve()
    if not path.is_dir():
        raise ValueError(f"找不到 Judge 模型目录 {path}，请设置 JUDGE_MODEL_PATH。")

    gpu, total_gib, free_gib = _select_gpu()
    if profile == "probe":
        budget = min(budget, max(0.0, free_gib - 2.0))
    budget = float(os.environ.get("JUDGE_MEMORY_GIB", budget))
    context = int(os.environ.get("JUDGE_MAX_MODEL_LEN", context))
    concurrency = int(concurrency if concurrency is not None else default_concurrency)
    if not math.isfinite(budget) or not 0 < budget < free_gib:
        raise ValueError(f"Judge 预算 {budget:g} GiB，GPU {gpu} 可用 {free_gib:.2f} GiB，请调整 JUDGE_MEMORY_GIB。")
    if context < 1 or concurrency < 1:
        raise ValueError("Judge 上下文长度及并发数必须为正数。")

    port = _local_port()
    base_url = f"http://127.0.0.1:{port}/v1"
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(path), "--served-model-name", model_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--enforce-eager",
        "--gpu-memory-utilization", f"{budget / total_gib:.8f}",
        "--max-model-len", str(context), "--max-num-seqs", str(concurrency),
        "--enable-prefix-caching", "--enable-chunked-prefill",
        "--max-num-batched-tokens", str(batched_tokens),
        "--disable-log-requests",
        "--disable-uvicorn-access-log",
    ]
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu, "VLLM_USE_V1": "0"}
    print(f"[judge:{profile}] GPU {gpu}, free {free_gib:.2f}/{total_gib:g} GiB, "
          f"budget {budget:g} GiB, context {context}, concurrency {concurrency}", flush=True)
    server = subprocess.Popen(command, env=env, start_new_session=True)
    # The server has its own process group. Relay termination through context cleanup.
    old_sigterm = signal.getsignal(signal.SIGTERM)

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    try:
        signal.signal(signal.SIGTERM, terminate)
        _wait_for_model(server, base_url, model_name)
        yield base_url, concurrency
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
        _stop_server(server)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one Stage 3 trainer with a local Judge.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("需要提供训练命令和单卡 CUDA_VISIBLE_DEVICES。")

    model_name, model_path = resolve_judge_model(
        load_config("sidreasoner"), model_name=args.model_name, model_path=args.model_path,
    )
    with local_judge(
        profile=training_profile(model_name, model_path), model_name=model_name,
        concurrency=args.concurrency, model_path=model_path,
    ) as (base_url, concurrency):
        prefix = "+custom_reward_function.reward_kwargs."
        command += [f"{prefix}judge_base_url={base_url}", f"{prefix}judge_concurrency={concurrency}"]
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "VLLM_USE_V1": "0"}
        return subprocess.run(command, env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
