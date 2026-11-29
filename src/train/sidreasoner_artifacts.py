"""解析并确认 SIDReasoner Stage 3 的实验产物路径。"""

import argparse
import os
import pprint
import re
import sys
from pathlib import Path
from uuid import uuid4

from config import load_config
from src.eval.result_routing import dataset_dir


PATH_LABELS = {
    "checkpoint_dir": "训练 checkpoint",
    "merged_dir": "FSDP 合并 checkpoint",
    "train_log": "训练日志",
    "metrics_path": "reward 指标 JSONL（启用多样性 reward 时）",
    "tmux_log_dir": "tmux 日志目录",
    "hydra_dir": "Hydra 配置与日志",
    "wandb_dir": "W&B 本地数据（启用 W&B 时）",
    "snapshot_dir": "配置快照目录",
    "evaluation_dir": "测试集评测 JSON",
    "diversity_dir": "多样性分析 JSON",
    "figures_dir": "分析图表与 CoT 长度统计",
}
SNAPSHOT_ENV = "CONFIG_SNAPSHOT_SIDREASONER"
CONFIRMED_ENV = "SIDREASONER_ARTIFACTS_CONFIRMED"


def artifact_paths(cfg, dataset):
    settings = cfg.get("rl", {}).get("artifacts") or {}
    experiment = settings.get("experiment")
    if not experiment:
        return None
    if not isinstance(experiment, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", experiment):
        raise ValueError("rl.artifacts.experiment 只支持字母、数字、点、下划线和连字符")

    category = cfg["data"]["categories"][dataset]
    fields = {"experiment": experiment, "dataset": dataset, "category": category,
              "dataset_dir": dataset_dir(category)}

    def resolve(template):
        return Path(template.format_map(fields)).expanduser().resolve()

    paths = {}
    for key in PATH_LABELS:
        if key != "metrics_path":
            if not settings.get(key):
                raise ValueError(f"请在 SIDReasoner config 中设置 rl.artifacts.{key}")
            paths[key] = resolve(settings[key])
    metrics = cfg["rl"].get("inter_query_diversity", {}).get("metrics_path")
    paths["metrics_path"] = resolve(metrics) if metrics else paths["train_log"].with_name(
        "interdiv_metrics.jsonl"
    )
    if paths["train_log"] == paths["metrics_path"]:
        raise ValueError("训练日志和 reward 指标 JSONL 必须使用不同文件")
    return paths


def artifacts_for_input(path, key, *, include_parent=False, confirm=False):
    """按输入路径匹配配置中的实验。"""
    cfg = load_config("sidreasoner")
    path = Path(path).resolve()
    datasets = [os.environ["DATASET"]] if os.environ.get("DATASET") else cfg["data"]["categories"]
    for dataset in datasets:
        paths = artifact_paths(cfg, dataset)
        if not paths:
            continue
        source = paths[key]
        if path.is_relative_to(source) or (include_parent and path == source.parent):
            if confirm:
                confirm_paths(cfg, dataset, paths)
            return paths
    return None


def is_confirmed():
    snapshot = os.environ.get(SNAPSHOT_ENV)
    return bool(snapshot and snapshot == os.environ.get(CONFIRMED_ENV))


def confirm_paths(cfg, dataset, paths, *, log=None, snapshot=None):
    if is_confirmed():
        return
    print(f"\nStage 3 实验 {cfg['rl']['artifacts']['experiment']}（{dataset}）", file=sys.stderr)
    diversity = cfg["rl"].get("inter_query_diversity", {})
    print(f"  ngram_n={diversity.get('ngram_n', 1)}，"
          f"td_norm={diversity.get('norm', diversity.get('td_norm', 'none'))}", file=sys.stderr)
    for key, label in PATH_LABELS.items():
        existing = "（已存在）" if paths[key].exists() else ""
        print(f"  {label}: {paths[key]}{existing}", file=sys.stderr)
    if log:
        print(f"  本次 tmux 日志: {log}", file=sys.stderr)
    if snapshot:
        print(f"  本次配置快照: {snapshot}", file=sys.stderr)
    print("确认以上路径？输入 y 继续，其他输入取消 [y/N] ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip() != "y":
        raise SystemExit("已取消启动。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    commands = parser.add_subparsers(dest="command", required=True)
    lookup = commands.add_parser("path")
    lookup.add_argument("keys", nargs="+", choices=tuple(PATH_LABELS))
    confirm = commands.add_parser("confirm")
    confirm.add_argument("--session")
    confirm.add_argument("--require", action="store_true")
    args = parser.parse_args()

    cfg = load_config("sidreasoner")
    try:
        paths = artifact_paths(cfg, args.dataset)
        if paths is None:
            if getattr(args, "require", False):
                parser.exit(1, "请先在 config/sidreasoner.py 中设置 rl.artifacts.experiment。\n")
            return
        if args.command == "path":
            for key in args.keys:
                print(paths[key])
            return

        log = paths["tmux_log_dir"] / f"{args.session}.log" if args.session else None
        snapshot = paths["snapshot_dir"] / f"sidreasoner_{uuid4().hex}.py"
        confirm_paths(cfg, args.dataset, paths, log=log, snapshot=snapshot)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(snapshot, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write("CONFIG = " + pprint.pformat(cfg, sort_dicts=False) + "\n")
        print(snapshot)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Stage 3 路径配置错误: {exc}\n")


if __name__ == "__main__":
    main()
