import argparse
import json
import os
import pprint
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from config import load_config
from src.data.splits import eval_suffix
from src.data.rpg import output_dir as rpg_dir
from src.eval.sidreasoner_metrics import aggregate_metrics
from src.train.common import resolve_category


SEEDS = (42, 43, 44, 45, 46)


def commands(args):
    launcher = [sys.executable]
    train = ["-m", f"src.train.{args.model}"]
    if args.model == "lc_rec":
        if args.nproc_per_node > 1:
            launcher.extend([
                "-m", "torch.distributed.run", "--standalone",
                f"--nproc-per-node={args.nproc_per_node}",
            ])
        if args.annotations:
            train.extend(["--annotations", args.annotations])
        if args.deepspeed:
            train.append("--deepspeed")
    method = ["--method", args.method] if args.model == "rearec" else []
    yield launcher + train + method
    if args.model != "tiger":  # TIGER 在训练结束后直接测试。
        yield [sys.executable, "-m", f"src.eval.{args.model}", *method]


def run_seed(args, base, category, directory, seed):
    cfg = deepcopy(base)
    cfg["training"]["seed"] = seed
    directory.mkdir()
    if args.model == "tiger":
        output = directory
        cfg["training"]["out"] = str(output)
    elif args.model == "rearec":
        cfg["training"]["output_root"] = str(directory)
        output = directory / category / args.method
    else:
        cfg["data"]["output_root"] = str(directory)
        output = directory / category

    snapshot = directory / "config.py"
    snapshot.write_text("CONFIG = " + pprint.pformat(cfg, sort_dicts=False) + "\n")
    env = {**os.environ, f"CONFIG_SNAPSHOT_{args.model.upper()}": str(snapshot.resolve())}
    print(f"[{args.model}] seed={seed} -> {output}", flush=True)
    for command in commands(args):
        subprocess.run(command, env=env, check=True)
    return json.loads((output / f"metrics{eval_suffix(category)}.json").read_text())["test"]


def main():
    parser = argparse.ArgumentParser(description="Train and test each seed independently")
    parser.add_argument("--output-root", type=Path, default=Path("runs/multi_seed"))
    models = parser.add_subparsers(dest="model", required=True)
    models.add_parser("tiger")
    models.add_parser("rpg")
    rearec = models.add_parser("rearec")
    rearec.add_argument("--method", choices=("prl", "erl"), default="prl")
    lc_rec = models.add_parser("lc_rec")
    lc_rec.add_argument("--annotations")
    lc_rec.add_argument("--nproc-per-node", type=int, default=1)
    lc_rec.add_argument("--deepspeed", action="store_true")
    args = parser.parse_args()

    cfg = deepcopy(load_config(args.model))
    category = resolve_category(cfg["data"])
    root = args.output_root / args.model / category
    if args.model == "rearec":
        root /= args.method
    if args.model == "rpg":
        if "index" in cfg["sid"]:
            root /= cfg["sid"]["type"]
        else:
            cfg["data"]["sid_path"] = str(rpg_dir(cfg["data"], category) / "sid.json")
        cfg["evaluation"].setdefault("seed", cfg["training"]["seed"])

    suffix = eval_suffix(category)
    root /= datetime.now().strftime("%Y%m%d_%H%M%S_%f") + suffix
    root.mkdir(parents=True)
    results = {
        seed: run_seed(args, cfg, category, root / f"seed_{seed}", seed)
        for seed in SEEDS
    }
    summary = aggregate_metrics(results)
    summary["test_set"] = suffix.lstrip("_") or "full"
    path = root / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    for metric, stats in summary["metrics"].items():
        print(f"{metric:<12} {stats['mean']:.6f} ± {stats['std']:.6f}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
