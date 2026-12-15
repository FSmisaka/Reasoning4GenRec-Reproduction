"""Stage 3 Reward 组成曲线: 逐 step 绘制正确性 / 多样性 / 总 reward 统计。

数据来源为训练写入的 reward 指标 JSONL，每个 train step 一行。

    critic/correctness_rewards/{mean,max,min}   正确性 reward(StepRule / Rollout-Beam)
    critic/diversity_rewards/{mean,max,min}     多样性 reward(BLEU / n-gram)
    critic/total_rewards/{mean,max,min}         总 reward(= verl critic/rewards)

在 DEFAULT_SERIES 中为每条曲线填写图例 label、JSONL 字段 key 和
日志路径 metrics（相对于仓库根目录）。--metrics 可让所有曲线读取同一个 JSONL。

用法(需 .venv 内有 matplotlib):
  DATASET=games .venv/bin/python -m src.eval.sidreasoner_reward_curves
  make games-sidreasoner-reward-curves                       # 等价
  make games-sidreasoner-reward-curves ARGS="--out /tmp/r.png"
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, rcParams  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, ".")

from config import load_config  # noqa: E402
from src.train.sidreasoner_artifacts import artifact_paths  # noqa: E402

SAVE_DPI = 300
REPO_ROOT = Path(__file__).resolve().parents[2]

# 配色与 sidreasoner_rl_curves.py 一致(蓝/红/灰主色 + 金色强调)
C_BLUE = "#3572C6"
C_RED = "#C94F4F"
C_GRAY = "#4B5563"
C_GOLD = "#F2B01E"

_LATIN_CANDIDATES = ("Times New Roman",)
_CJK_CANDIDATES = ("Songti SC", "SimSun", "STSong")

# 支持的 reward 统计键(校验 + 文档), 绘图取值时经 KEY_ALIASES 兼容旧字段
SUPPORTED_KEYS = tuple(
    f"critic/{g}_rewards/{s}"
    for g in ("correctness", "diversity", "total")
    for s in ("mean", "max", "min")
)
SUPPORTED_KEYS += ('niche/c1_mean', 'niche/c2_mean','niche/c3_mean')
SUPPORTED_KEYS += ('td_mean', 'td_success_mean', 'neighbor_sim_mean', 'valid_neighbors_mean')

KEY_ALIASES = {
    "critic/correctness_rewards/mean": "base_reward_mean",
    "critic/diversity_rewards/mean": "intrinsic_mean",
    "critic/total_rewards/mean": "augmented_reward_mean",
}

# 每条曲线用 metrics 指定 JSONL 的仓库相对路径，用 key 指定要绘制的字段。
# 也可在调用 plot_reward_curves(series=...) 时整体替换。
DEFAULT_SERIES = [
    {"label": "Correctness",
     "metrics": "logs/Video_Games/rolloutbeam_llmjudge_batch_minmax_Qwen8B/interdiv_metrics.jsonl",
     "key": "critic/correctness_rewards/mean", "color": C_BLUE, "ls": "-", "marker": None},
    {"label": "LLM Judge Diversity",
     "metrics": "logs/Video_Games/rolloutbeam_llmjudge_batch_minmax_Qwen8B/interdiv_metrics.jsonl",
     "key": "critic/diversity_rewards/mean", "color": C_RED, "ls": "-", "marker": None},
]
'''
DEFAULT_SERIES = [
    {"label": "niche1",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_niche_interdiv_metrics.jsonl",
     "key": "niche/c1_mean", "color": C_RED, "ls": "-", "marker": None},
    {"label": "niche2",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_niche_interdiv_metrics.jsonl",
     "key": "niche/c2_mean", "color": C_BLUE, "ls": "-", "marker": None},
    {"label": "niche3",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_niche_interdiv_metrics.jsonl",
     "key": "niche/c3_mean", "color": C_GRAY, "ls": "-", "marker": None},
]
'''

REWARD_COMPONENT_SERIES = [
    {"label": "Correctness", "key": "critic/correctness_rewards/mean", "color": C_BLUE},
    {"label": "Diversity", "key": "critic/diversity_rewards/mean", "color": C_RED},
    {"label": "Total", "key": "critic/total_rewards/mean", "color": C_GRAY},
]

'''
DEFAULT_SERIES = [
    {"label": "Correctness (Beam x n-gram)",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_ngram_interdiv_metrics.jsonl",
     "key": "critic/correctness_rewards/mean", "color": C_BLUE, "ls": ":", "marker": "v"},
    {"label": "Diversity (Beam x n-gram)",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_ngram_interdiv_metrics.jsonl",
     "key": "critic/diversity_rewards/mean", "color": C_RED, "ls": ":", "marker": "D"},
    {"label": "Total (Beam x n-gram)",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_ngram_interdiv_metrics.jsonl",
     "key": "critic/total_rewards/mean", "color": C_GRAY, "ls": "-.", "marker": "^"},

    {"label": "Correctness (Beam x llmjudge)",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_llmjudge_interdiv_metrics.jsonl",
     "key": "critic/correctness_rewards/mean", "color": C_BLUE, "ls": "-", "marker": None},
    {"label": "Diversity (Beam x llmjudge)",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_llmjudge_interdiv_metrics.jsonl",
     "key": "critic/diversity_rewards/mean", "color": C_RED, "ls": "-", "marker": None},
    {"label": "Total (Beam x llmjudge)",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_llmjudge_interdiv_metrics.jsonl",
     "key": "critic/total_rewards/mean", "color": C_GRAY, "ls": "-", "marker": None},

    {"label": "Correctness (Beam x niche)",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_niche_interdiv_metrics.jsonl",
     "key": "critic/correctness_rewards/mean", "color": C_BLUE, "ls": "-", "marker": None},
    {"label": "Diversity (Beam x niche)",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_niche_interdiv_metrics.jsonl",
     "key": "critic/diversity_rewards/mean", "color": C_RED, "ls": "-", "marker": None},
    {"label": "Total (Beam x niche)",
     "metrics": "logs/Video_Games_stage3_rl_Qwen3-1.7B_rolloutbeam_niche_interdiv_metrics.jsonl",
     "key": "critic/total_rewards/mean", "color": C_GRAY, "ls": "-", "marker": None},
]
'''

def setup_style():
    """印刷尺寸优先的样式(与 sidreasoner_rl_curves.py 完全一致)。"""
    avail = {f.name for f in font_manager.fontManager.ttflist}
    latin = [f for f in _LATIN_CANDIDATES if f in avail]
    cjk = [f for f in _CJK_CANDIDATES if f in avail]
    rcParams["font.family"] = latin + cjk + ["DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False
    rcParams["mathtext.fontset"] = "stix"
    rcParams.update(
        {
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "axes.edgecolor": "#8A8F98",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": "#444950",
            "ytick.color": "#444950",
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def load_metrics(path: str) -> list:
    """读 JSONL -> 按 step 升序的 record 列表(坏行跳过并告警)。"""
    records = []
    with open(path, "r") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"[warn] {path}:{i + 1} 非法 JSON, 跳过")
                continue
            if "step" in rec:
                records.append(rec)
    records.sort(key=lambda r: int(r["step"]))
    return records


def series_points(records: list, key: str) -> list:
    """一条折线的 (step, value) 序列(缺 step / 缺键的行自然跳过)。

    新键缺失时按 KEY_ALIASES 回退旧字段(base_reward_mean 等, 兼容
    本改动之前产生的 JSONL; 旧字段无 max/min, 折线只含 mean)。
    """
    if key not in SUPPORTED_KEYS:
        raise ValueError(f"未知统计键 {key!r}, 可选: {SUPPORTED_KEYS}")
    alias = KEY_ALIASES.get(key)
    pts = []
    for rec in records:
        v = rec.get(key)
        if v is None and alias is not None:
            v = rec.get(alias)
        if v is not None:
            pts.append((int(rec["step"]), float(v)))
    return sorted(pts)


def plot_reward_curves(
    dataset: str = "games",
    series: list = None,
    out_path: str = None,
    metrics_path: str = None,
    results_root: str = "results/sidreasoner",
    figsize=(5.5, 2.8),
    xtick_every: int = 200,
):
    """画一张"reward 统计 vs RL step"的多曲线图, 返回保存路径。

    Args:
        dataset: games / office / industrial，用于图表标题和默认输出目录。
        series: 折线配置(默认 DEFAULT_SERIES)，每条包含 label / metrics / key，
            可选 color / ls / marker。
        out_path: 输出 png(默认 results/sidreasoner/<D>/figures/rewards.png)。
        metrics_path: 所有曲线统一读取的 JSONL 路径。输入文件的相对路径以仓库根为基准。
        figsize / xtick_every: 图尺寸与横轴刻度间隔。
    """
    cfg = load_config("sidreasoner")
    category = cfg["data"]["categories"][dataset]
    series = [dict(s) for s in (series if series is not None else DEFAULT_SERIES)]

    setup_style()
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    all_steps = []
    plotted = 0
    for s in series:
        path = REPO_ROOT / (metrics_path or s["metrics"])
        if not path.is_file():
            print(f"[warn] {s['label']} 的 JSONL 不存在: {path}, 跳过该折线")
            continue
        pts = series_points(load_metrics(path), s["key"])
        if not pts:
            print(f"[warn] {path}: 无 {s['key']} 可用数据, 跳过该折线")
            continue
        steps = [p[0] for p in pts]
        vals = [p[1] for p in pts]
        all_steps.extend(steps)
        ax.plot(steps, vals, color=s.get("color", C_GOLD), ls=s.get("ls", "-"),
                marker=s.get("marker", "o"), ms=3.5, lw=1.3,
                markeredgewidth=0.9, markerfacecolor="white", label=s["label"])
        print(f"[{os.path.basename(path)}] {s['key']}: {len(pts)} 个点, "
              f"step {steps[0]}-{steps[-1]}, {min(vals):.4f}~{max(vals):.4f}")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        raise SystemExit("没有可绘制的数据，请检查 DEFAULT_SERIES 的 metrics、key 或 --metrics 路径")

    if all_steps:
        lo = (min(all_steps) // 100) * 100
        hi = ((max(all_steps) + 99) // 100) * 100
        ax.set_xticks(range(lo, hi + 1, xtick_every))
    ax.set_xlabel("RL training step")
    ax.set_ylabel("Reward")
    ax.set_title(f"{category} · Stage 3 Reward")
    ax.grid(True, ls=":", lw=0.6, alpha=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # 图例置于图片下方(与 sidreasoner_rl_curves.py 一致)
    fig.legend(loc="outside lower center",
               ncol=3 if plotted >= 5 else min(4, plotted),
               frameon=False, columnspacing=1.4, handlelength=1.8)

    if out_path is None:
        from src.eval.result_routing import DATASET_DIRS

        paths = artifact_paths(cfg, dataset) if results_root == "results/sidreasoner" else None
        out_dir = paths["figures_dir"] if paths else os.path.join(results_root, DATASET_DIRS[category], "figures")
        out_path = os.path.join(out_dir, "rewards.png")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=os.environ.get("DATASET", "games"),
                    choices=("games", "office", "industrial"))
    ap.add_argument("--metrics", default=None,
                    help="让所有曲线读取同一个 JSONL，相对路径以仓库根为基准")
    ap.add_argument("--components", action="store_true",
                    help="用 --metrics 中的正确性、多样性和总 reward 均值画图")
    ap.add_argument("--out", default=None, help="输出 png 路径")
    args = ap.parse_args()
    if args.components and not args.metrics:
        ap.error("--components 需要 --metrics")

    plot_reward_curves(
        dataset=args.dataset,
        series=REWARD_COMPONENT_SERIES if args.components else None,
        out_path=args.out,
        metrics_path=args.metrics,
    )


if __name__ == "__main__":
    main()
