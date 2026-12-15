"""Stage 3 (RL) 训练曲线: 按 step 对比不同 reward 变体在思考模式评测下的指标。

输入一个指标名(如 NDCG@10), 输出一张 3 条折线的对比图, 保存到
results/sidreasoner/<Dataset>/figures/<指标>.png。

数据来源(与评测产物结构一一对应, 无需额外记录):
- think_<variant>/step_N.json          贪心评测 -> 逐样本记录, 现场重算指标
- think_<variant>_temp/step_N_summary  采样评测 -> mean 折线 + 95% 置信区间
  浅色高透明带(alpha=0.15)

指标可选: NDCG@5 / NDCG@10 / HR@5 / HR@10(Recall/HitRate 均识别为 HR;
重算走 sidreasoner_metrics.compute_metrics, K 需不超过评测束宽 10)。

用法(服务器, 需 .venv 内有 matplotlib):
  DATASET=games .venv/bin/python -m src.eval.sidreasoner_rl_curves --metric NDCG@10
  DATASET=games .venv/bin/python -m src.eval.sidreasoner_rl_curves --all   # 4 张全画
或经 make: make games-sidreasoner-curves              # 默认 --all
          make games-sidreasoner-curves ARGS="--metric HR@10"
"""

import argparse
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, rcParams  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, ".")

from config import load_config  # noqa: E402
from src.eval.result_routing import DATASET_DIRS, RESULT_ROOT  # noqa: E402
from src.eval.sidreasoner_metrics import compute_metrics, load_item_names  # noqa: E402
from src.train.sidreasoner_artifacts import artifact_paths  # noqa: E402

SAVE_DPI = 300

# 配色与参考绘图脚本一致(蓝/红/灰主色 + 金色强调)
C_BLUE = "#3572C6"
C_RED = "#C94F4F"
C_GRAY = "#4B5563"
C_GOLD = "#F2B01E"

_LATIN_CANDIDATES = ("Times New Roman",)
_CJK_CANDIDATES = ("Songti SC", "SimSun", "STSong")

# 支持的指标(别名归一: Recall*/HitRate* -> HR*)
METRIC_ALIASES = {
    "ndcg": "NDCG",
    "hr": "HR",
    "hitrate": "HR",
    "recall": "HR",
    "recallhitrate": "HR",
    "hitraterecall": "HR",
}
SUPPORTED_METRICS = ("NDCG@5", "NDCG@10", "HR@5", "HR@10")

# 曲线注册表: 以后加新折线只需在此追加一行(label=图例, subdir=结果子目录)。
# 也可在调用 plot_rl_metric(series=...) 时整体替换/增删。
# _temp 系列(采样评测)的 step_N_summary.json 含 95% 置信区间,
# 以浅色高透明带绘制; 颜色与对应贪心变体同色、点线区分。
DEFAULT_SERIES = [
    {"label": "Rollout-Beam",
     "subdir": "think_rolloutbeam", "color": C_BLUE, "ls": "-", "marker": "o"},
    {"label": "llmjudge",
     "subdir": "think_rolloutbeam_llmjudge_batch_minmax_Qwen8B", "color": C_RED, "ls": ":", "marker": "s"},
]
'''
DEFAULT_SERIES = [
    {"label": "Rollout-Beam (OneRec-Think)",
     "subdir": "think_rolloutbeam", "color": C_BLUE, "ls": "-", "marker": "o"},
    {"label": "Rollout-Beam x R_div (OneReason)",
     "subdir": "think_rolloutbeam_div", "color": C_RED, "ls": "--", "marker": "s"},
    {"label": "StepRule (SIDReasoner)",
     "subdir": "think_steprule", "color": C_GRAY, "ls": "-.", "marker": "^"},
    {"label": "Rollout-Beam (temp)",
     "subdir": "think_rolloutbeam_temp", "color": C_BLUE, "ls": ":", "marker": "v"},
    {"label": "StepRule (temp)",
     "subdir": "think_steprule_temp", "color": C_GRAY, "ls": ":", "marker": "D"},
    {"label": "BLEU",
     "subdir": "think_bleu", "color": C_BLUE, "ls": "-", "marker": "o"},
    {"label": "N-Gram",
     "subdir": "think_ngram", "color": C_RED, "ls": "--", "marker": "s"},
    {"label": "Rollout-Beam + Hash",
     "subdir": "think_rolloutbeam_hash", "color": C_GOLD, "ls": "-.", "marker": "P"},
]
'''

# SIDReasoner 官方论文(arXiv:2603.23183, Table 2)思考模式的最终结果,
# 以水平参考线画在图中。每数据集 4 项: HR@5 / NDCG@5 / HR@10 / NDCG@10
# (即 Recall@5, NDCG@5, Recall@10, NDCG@10)。
PAPER_BASELINE = {
    "Games": {"HR@5": 0.0710, "NDCG@5": 0.0460,
              "HR@10": 0.1031, "NDCG@10": 0.0563},
    "Office": {"HR@5": 0.1373, "NDCG@5": 0.1119,
               "HR@10": 0.1648, "NDCG@10": 0.1208},
    "Industrial": {"HR@5": 0.1109, "NDCG@5": 0.0905,
                   "HR@10": 0.1438, "NDCG@10": 0.1010},
}


def setup_style():
    """印刷尺寸优先的样式(与仓库统一绘图规范一致)。"""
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


def normalize_metric(metric: str) -> str:
    """把 NDCG@10 / Recall@10 / HitRate(HR)@5 等别名归一为 NDCG@K / HR@K。"""
    m = re.match(r"^([A-Za-z()\s]+)@(\d+)$", str(metric).strip())
    if not m:
        raise ValueError(f"指标名格式应为 <名称>@<K>, 收到: {metric!r}")
    name = re.sub(r"[^a-z]", "", m.group(1).lower())
    if name not in METRIC_ALIASES:
        raise ValueError(f"未知指标 {metric!r}, 可选: {SUPPORTED_METRICS}")
    return f"{METRIC_ALIASES[name]}@{int(m.group(2))}"


def metric_ylabel(metric_key: str) -> str:
    return f"{metric_key} (Recall)" if metric_key.startswith("HR@") else metric_key


def _step_files(subdir_path: str):
    """扫描目录, 返回 {step: (greedy_path, summary_path)}(_own 后缀兼容)。"""
    found = {}
    if not os.path.isdir(subdir_path):
        return found
    for fname in os.listdir(subdir_path):
        m = re.match(r"^step_(\d+)(?:_own)?\.json$", fname)
        if m:
            step = int(m.group(1))
            found.setdefault(step, [None, None])[0] = os.path.join(subdir_path, fname)
            continue
        m = re.match(r"^step_(\d+)(?:_own)?_summary\.json$", fname)
        if m:
            step = int(m.group(1))
            found.setdefault(step, [None, None])[1] = os.path.join(subdir_path, fname)
    return found


def series_points(subdir_path, item_names, metric_key):
    """一条折线的 (step, mean, ci95_lower, ci95_upper) 序列, 按 step 升序。

    - 采样评测(step_N_summary.json): 直接取 aggregate.metrics 的
      mean / ci95_lower / ci95_upper(95% 置信区间);
    - 贪心评测(step_N.json): 逐样本记录现场重算, 无置信区间(后两项为 None)。
    缺 step 的折线自然到此截断。
    """
    pts = []
    for step, (greedy, summary) in sorted(_step_files(subdir_path).items()):
        if summary is not None:
            with open(summary, "r") as f:
                agg = json.load(f)["aggregate"]["metrics"]
            if metric_key not in agg:
                print(f"[warn] {summary}: 无指标 {metric_key}, 跳过")
                continue
            m = agg[metric_key]
            lo = m.get("ci95_lower")
            hi = m.get("ci95_upper")
            pts.append((step, float(m["mean"]),
                        None if lo is None else float(lo),
                        None if hi is None else float(hi)))
        else:
            with open(greedy, "r") as f:
                test_data = json.load(f)
            mets = compute_metrics(test_data, item_names)
            if metric_key not in mets:
                print(f"[warn] {greedy}: 无指标 {metric_key}(束宽不足?), 跳过")
                continue
            pts.append((step, float(mets[metric_key]), None, None))
    return pts


def plot_rl_metric(
    metric,
    dataset="games",
    series=None,
    out_path=None,
    root=None,
    figsize=(5.5, 2.8),
    xtick_every=200,
    paper_baseline=True,
):
    """画一张"指标 vs RL step"的多变体对比折线图, 返回保存路径。

    Args:
        metric: 指标名(别名见 normalize_metric), 如 NDCG@10 / Recall@5。
        dataset: games / office / industrial。
        series: 折线配置列表(默认 DEFAULT_SERIES), 元素含
            label / subdir / color / ls / marker, 可只给 label+subdir。
        out_path: 输出路径(默认 results/sidreasoner/<D>/figures/<指标>.png)。
        root: 结果根目录(默认 results/sidreasoner, 供测试注入)。
        figsize / xtick_every: 图尺寸与横轴刻度间隔。
        paper_baseline: 是否叠加官方论文最终结果的水平参考线
            (金色点线, 数据见 PAPER_BASELINE; 指标不在表中时自动跳过)。
    """
    cfg = load_config("sidreasoner")
    category = cfg["data"]["categories"][dataset]
    ds_dir = DATASET_DIRS[category]
    paths = artifact_paths(cfg, dataset) if root is None else None
    root = root or RESULT_ROOT
    info_file = os.path.join(
        cfg["data"]["root"], "info", f"{category}_5_2016-10-2018-11.txt"
    )
    item_names = load_item_names(info_file)

    metric_key = normalize_metric(metric)
    if paths and series is None:
        series = list(DEFAULT_SERIES)
        sources = {os.path.realpath(os.path.join(root, ds_dir, s["subdir"])) for s in series}
        if str(paths["evaluation_dir"]) not in sources:
            series.append({"label": cfg["rl"]["artifacts"]["experiment"],
                           "subdir": paths["evaluation_dir"], "color": C_GOLD})
    series = [dict(s) for s in (series if series is not None else DEFAULT_SERIES)]

    setup_style()
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    all_steps = []
    plotted = 0
    for s in series:
        source = os.path.join(root, ds_dir, s["subdir"])
        pts = series_points(source, item_names, metric_key)
        if not pts:
            print(f"[warn] {source}: 没有 {metric_key} 可用的 step 文件, 跳过该折线")
            continue
        steps = [p[0] for p in pts]
        vals = [p[1] for p in pts]
        lowers = [p[2] for p in pts]
        uppers = [p[3] for p in pts]
        all_steps.extend(steps)
        ax.plot(steps, vals, color=s.get("color", C_GOLD), ls=s.get("ls", "-"),
                marker=s.get("marker", "o"), ms=3.5, lw=1.3,
                markeredgewidth=0.9, markerfacecolor="white",
                label=s["label"])
        # 采样评测(summary 带 95% 置信区间): 画浅色高透明的置信带
        if any(lo is not None for lo in lowers):
            ax.fill_between(steps, lowers, uppers,
                            color=s.get("color", C_GOLD), alpha=0.15, lw=0)
        ci_txt = (f", 95%CI 半宽~{(uppers[0] - lowers[0]) / 2:.4f}"
                  if lowers[0] is not None else "")
        print(f"[{source}] {len(pts)} 个点: "
              f"step {steps[0]}-{steps[-1]}, {metric_key} "
              f"{min(vals):.4f}~{max(vals):.4f}{ci_txt}")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        raise SystemExit(f"没有任何折线有数据({metric_key}), 不出图")

    # 官方论文最终结果的水平参考线(金色点线, 参与图例)
    n_handles = plotted
    if (paper_baseline and ds_dir in PAPER_BASELINE
            and metric_key in PAPER_BASELINE[ds_dir]):
        ref = PAPER_BASELINE[ds_dir][metric_key]
        ax.axhline(ref, color=C_GOLD, ls=":", lw=1.2,
                   label="SIDReasoner")
        print(f"[baseline] {ds_dir} {metric_key} = {ref} (论文值, 水平线)")
        n_handles += 1

    if all_steps:
        lo = (min(all_steps) // 100) * 100
        hi = ((max(all_steps) + 99) // 100) * 100
        ax.set_xticks(range(lo, hi + 1, xtick_every))
    ax.set_xlabel("RL training step")
    ax.set_ylabel(metric_ylabel(metric_key))
    ax.set_title(f"{ds_dir} · Stage 3 RL")
    ax.grid(True, ls=":", lw=0.6, alpha=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # 图例置于图片下方(outside lower center + constrained_layout, 不与内容重叠)
    fig.legend(loc="outside lower center",
               ncol=3 if n_handles >= 5 else min(4, n_handles),
               frameon=False, columnspacing=1.4, handlelength=1.8)

    if out_path is None:
        out_dir = paths["figures_dir"] if paths else os.path.join(root, ds_dir, "figures")
        out_path = os.path.join(out_dir, f"{metric_key}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metric", default=None,
                    help="指标名, 如 NDCG@10 / HR@5(Recall/HitRate 等别名均可)")
    ap.add_argument("--all", action="store_true",
                    help=f"一次画全部 {len(SUPPORTED_METRICS)} 张: {', '.join(SUPPORTED_METRICS)}")
    ap.add_argument("--dataset", default=os.environ.get("DATASET", "games"),
                    choices=("games", "office", "industrial"))
    ap.add_argument("--no-baseline", action="store_true",
                    help="不叠加官方论文最终结果的水平参考线")
    args = ap.parse_args()

    if args.all:
        metrics = list(SUPPORTED_METRICS)
    elif args.metric:
        metrics = [normalize_metric(args.metric)]
    else:
        ap.error("请给 --metric <指标> 或 --all")

    for m in metrics:
        plot_rl_metric(m, dataset=args.dataset,
                       paper_baseline=not args.no_baseline)


if __name__ == "__main__":
    main()
