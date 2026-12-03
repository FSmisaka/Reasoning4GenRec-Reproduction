"""绘制多样性分析指标随 RL training step 变化的曲线。

用法：
  .venv/bin/python -m src.analysis.diversity_curves \
      results/diversity/Games
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

from src.eval.sidreasoner_reward_curves import C_BLUE, C_RED, SAVE_DPI, setup_style
from src.train.sidreasoner_artifacts import artifacts_for_input

import matplotlib.pyplot as plt


# 每个条目对应一条折线。subdir 相对于数据集目录，key 为 JSON 字段路径。
# 对比不同 reward 时，为同一个 key 配置不同的 subdir。
DEFAULT_SERIES = (
    {"subdir": "think_rolloutbeam", "key": ("text", "duplication", "cosine", "mean"),
     "label": "Cosine", "color": C_BLUE, "ls": "-", "marker": "o"},
    {"subdir": "think_rolloutbeam", "key": ("text", "duplication", "jaccard3", "mean"),
     "label": "3-gram Jaccard", "color": C_RED, "ls": "--", "marker": "s"},
    {"subdir": "think_rolloutbeam_ngram", "key": ("text", "duplication", "cosine", "mean"),
     "label": "Cosine", "color": C_BLUE, "ls": ":", "marker": "^"},
    {"subdir": "think_rolloutbeam_ngram", "key": ("text", "duplication", "jaccard3", "mean"),
     "label": "3-gram Jaccard", "color": C_RED, "ls": "-.", "marker": "D"},
    {"subdir": "think_rolloutbeam_hash", "key": ("text", "duplication", "cosine", "mean"),
     "label": "Cosine", "color": C_BLUE, "ls": "--", "marker": "P"},
    {"subdir": "think_rolloutbeam_hash", "key": ("text", "duplication", "jaccard3", "mean"),
     "label": "3-gram Jaccard", "color": C_RED, "ls": ":", "marker": "X"},
)

STEP_FILE = re.compile(r"step_(\d+)(?:_own)?\.json")


def _step_files(folder: Path) -> dict[int, Path]:
    files = {}
    for path in sorted(folder.iterdir()):
        match = STEP_FILE.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        step = int(match[1])
        if step in files:
            raise ValueError(f"step {step} 有两份结果文件：{files[step]} 和 {path}")
        files[step] = path
    return files


def _read_series(files, keys) -> dict[tuple[str, ...], list[tuple[int, float]]]:
    """每个 step 文件只读取一次，按步数升序收集各指标的有效值。"""
    points = {key: [] for key in keys}
    for step, path in sorted(files.items()):
        try:
            with path.open(encoding="utf-8") as stream:
                result = json.load(stream)
        except ValueError as exc:
            raise ValueError(f"{path} JSON 解析失败：{exc}") from exc

        for key, series_points in points.items():
            value = result
            for field in key:
                value = value.get(field) if isinstance(value, dict) else None
            if type(value) in (int, float) and math.isfinite(value):
                series_points.append((step, value))
            else:
                print(f"[warn] {path} 缺少有效的 {'.'.join(key)}，跳过该点", file=sys.stderr)
    return points


def plot_diversity_curves(folder: Path, out_path: Path | None = None) -> Path:
    """绘制 DEFAULT_SERIES 中配置的指标，并返回图片路径。"""
    folder = folder.resolve()
    direct_files = _step_files(folder)
    keys_by_source = {}
    specs = {}
    for spec in DEFAULT_SERIES:
        source = folder if direct_files else folder / spec["subdir"]
        key = spec["key"]
        keys_by_source.setdefault(source, []).append(key)
        specs.setdefault((source, key), spec)

    points_by_source = {}
    for source, keys in keys_by_source.items():
        files = direct_files or (_step_files(source) if source.is_dir() else {})
        if not files:
            print(f"[warn] {source} 中没有 step_N.json 或 step_N_own.json，跳过该实验",
                  file=sys.stderr)
        points_by_source[source] = _read_series(files, keys)

    curves = []
    for (source, key), spec in specs.items():
        points = points_by_source[source][key]
        if points:
            label = spec["label"]
            if not direct_files:
                label = f"{spec['subdir'].removeprefix('think_')} · {label}"
            curves.append((spec, label, points))
    if not curves:
        raise ValueError(f"{folder} 中没有可绘制的指标数据")
    steps = sorted({step for _, _, points in curves for step, _ in points})

    output = out_path
    if output is None:
        paths = artifacts_for_input(folder, "diversity_dir", include_parent=True)
        if paths:
            name = "diversity_curves.png" if direct_files else "diversity_comparison.png"
            output = paths["figures_dir"] / name
        else:
            output = folder / "diversity_curves.png"
    if not output.suffix:
        output = output.with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context():
        setup_style()
        legend_columns = min(2, len(curves))
        extra_rows = math.ceil(len(curves) / legend_columns) - 1
        fig, ax = plt.subplots(figsize=(5.5, 2.8 + 0.2 * extra_rows), constrained_layout=True)
        try:
            for spec, label, points in curves:
                xs, ys = zip(*points)
                ax.plot(xs, ys, label=label, color=spec["color"],
                        ls=spec["ls"], marker=spec["marker"], ms=3.5, lw=1.3,
                        markeredgewidth=0.9, markerfacecolor="white")

            stride = max(1, math.ceil((len(steps) - 1) / 9))
            ax.set_xticks((*steps[:-1:stride], steps[-1]))
            ax.set_xlabel("RL training step")
            ax.set_ylabel("Mean pairwise similarity")
            title = f"{folder.parent.name} · {folder.name}" if direct_files else f"{folder.name} · Diversity"
            ax.set_title(title)
            ax.grid(True, ls=":", lw=0.6, alpha=0.6)
            ax.spines[["top", "right"]].set_visible(False)

            # constrained_layout 为图下方的图例预留空间。
            fig.legend(loc="outside lower center", ncol=legend_columns,
                       frameon=False, columnspacing=1.4, handlelength=1.8)
            fig.savefig(output, dpi=SAVE_DPI, bbox_inches="tight")
        finally:
            plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "folder", type=Path, help="包含各 reward 实验子目录的数据集目录，也可传单个实验目录",
    )
    parser.add_argument("--out", type=Path, help="输出图片路径（默认写入输入目录的 diversity_curves.png）")
    args = parser.parse_args()
    try:
        output = plot_diversity_curves(args.folder, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"[saved] {output}")


if __name__ == "__main__":
    main()
