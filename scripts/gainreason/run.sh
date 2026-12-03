#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

PY="${PY:-.venv/bin/python}"
: "${DATASET:?请设置 DATASET=games、office 或 industrial}"
devices=()
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
fi

train() {
    if [[ ${#devices[@]} -gt 1 ]]; then
        "$PY" -m torch.distributed.run --standalone --nproc_per_node="${#devices[@]}" -m "$@"
    else
        "$PY" -m "$@"
    fi
}

case "${1:-}" in
    teacher)
        "$PY" -m src.data.gainreason_teacher
        ;;
    itemic|activation)
        train src.train.gainreason "$1"
        ;;
    rl)
        train src.train.gainreason_rl
        ;;
    eval)
        "$PY" -m src.eval.gainreason
        ;;
    all)
        "$PY" - <<'PYTHON'
import os

from config import load_config
from src.data.gainreason import reasoning_path

data = load_config("gainreason")["data"]
dataset = os.environ["DATASET"]
path = reasoning_path(data, data["categories"][dataset])
if not path.is_file() or not path.stat().st_size:
    raise SystemExit(f"GainReason 缺少离线推理文件 {path}，请先运行 make {dataset}-gainreason-teacher")
PYTHON
        train src.train.gainreason itemic
        MODEL= train src.train.gainreason activation
        MODEL= train src.train.gainreason_rl
        MODEL= "$PY" -m src.eval.gainreason
        ;;
    *)
        echo "用法: bash scripts/gainreason/run.sh {teacher|itemic|activation|rl|eval|all}" >&2
        exit 2
        ;;
esac
