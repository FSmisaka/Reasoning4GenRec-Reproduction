#!/usr/bin/env bash
# 批量思考模式评测: 对一个实验目录下所有 global_step_*/actor_merged
# 从大到小逐 checkpoint 评测(带温度采样 + 多 seed 聚合由 config 决定)。
#
# 关键特性: 启动时保存 config 快照,
# 整个 sweep 期间经 CONFIG_SNAPSHOT_SIDREASONER 固定使用该快照 ——
# sweep 运行中修改 config/ 不影响本任务后续 checkpoint。
#
# 用法:
#   make games-sidreasoner-think-sweep    # 从 rl.artifacts.merged_dir 读取
#   DATASET=games bash scripts/sidreasoner/think_sweep.sh \
#       checkpoints/RecRL_Reasoning/Video_Games_stage3_rl_Qwen3-1.7B
# 可选环境变量:
#   FROM=1700 TO=100   步数范围过滤(默认全部)
#   CUDA_VISIBLE_DEVICES=0   指定 GPU(评测需独占一整卡)
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${DATASET:?需要设置 DATASET=games|office|industrial}"
FROM=${FROM:-999999}
TO=${TO:-0}
PY=${PY:-.venv/bin/python}
source scripts/sidreasoner/artifacts.sh
stage3_confirm
merged_dir=$(stage3_path merged_dir)
if [[ -n "${merged_dir}" ]]; then
    if [[ -n "${1:-}" && "$(cd "$1" && pwd -P)" != "${merged_dir}" ]]; then
        echo "已启用 rl.artifacts，请在 config 中设置 merged_dir。" >&2
        exit 1
    fi
    ROOT_DIR=${merged_dir}
else
    ROOT_DIR=${1:?用法: DATASET=games bash scripts/sidreasoner/think_sweep.sh <模型实验目录>}
fi

# ---- 快照 config, 本 sweep 全程固定 ----
if [[ -z "${CONFIG_SNAPSHOT_SIDREASONER:-}" ]]; then
    SNAP_DIR="${PWD}/temp/config_snapshots"
    mkdir -p "$SNAP_DIR"
    SNAP_FILE=$(mktemp -d "${SNAP_DIR}/sidreasoner_XXXXXX")/sidreasoner.py
    cp config/sidreasoner.py "$SNAP_FILE"
    export CONFIG_SNAPSHOT_SIDREASONER="${SNAP_FILE}"
fi
SNAP_FILE=${CONFIG_SNAPSHOT_SIDREASONER}
echo ">>> config 快照: $SNAP_FILE"
echo ">>> think_temperature=$($PY -c "from config import load_config; print(load_config('sidreasoner')['evaluation'].get('think_temperature'))")  eval_seeds=$($PY -c "from config import load_config; print(load_config('sidreasoner')['evaluation'].get('eval_seeds'))")"

# ---- 收集 checkpoint(从大到小, 按 FROM/TO 过滤) ----
STEPS=$(for dir in "$ROOT_DIR"/global_step_*; do
    if [[ -d "$dir" && "${dir##*/}" =~ ^global_step_([0-9]+)$ ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
    fi
done | sort -rn \
    | awk -v from="$FROM" -v to="$TO" '$1 <= from && $1 >= to')
[ -n "$STEPS" ] || { echo "未找到 global_step_* checkpoint: $ROOT_DIR"; exit 1; }
echo ">>> 待评测 checkpoint(共 $(echo "$STEPS" | wc -l | tr -d ' ') 个): $(echo $STEPS | tr '\n' ' ')"

# ---- 逐个评测(每个 checkpoint 独立进程, 用同一份快照 config) ----
for S in $STEPS; do
    MODEL="$ROOT_DIR/global_step_$S/actor_merged"
    [ -d "$MODEL" ] || { echo ">>> 跳过(无 actor_merged): $MODEL"; continue; }
    echo "===== [$(date '+%F %T')] think eval: $MODEL ====="
    DATASET=$DATASET MODEL=$MODEL $PY -m src.eval.sidreasoner_eval_think
done
echo "===== sweep 完成: $ROOT_DIR (config 快照: $SNAP_FILE) ====="
