# 调用方先切到仓库根并设置 PY、DATASET。
stage3_confirm() {
    if [[ -n "${CONFIG_SNAPSHOT_SIDREASONER:-}" &&
          "${SIDREASONER_ARTIFACTS_CONFIRMED:-}" == "${CONFIG_SNAPSHOT_SIDREASONER}" ]]; then
        return
    fi
    local snapshot
    snapshot=$("${PY}" -m src.train.sidreasoner_artifacts "${DATASET}" confirm "$@") || return
    if [[ -n "${snapshot}" ]]; then
        export CONFIG_SNAPSHOT_SIDREASONER="${snapshot}"
        export SIDREASONER_ARTIFACTS_CONFIRMED="${snapshot}"
    fi
}

stage3_path() {
    "${PY}" -m src.train.sidreasoner_artifacts "${DATASET}" path "$@"
}

# 兼容旧的 Stage 3 checkpoint 目录，CKPT_ROOT 优先于 RL_SUFFIX。
stage3_legacy_checkpoint_root() {
    if [[ -n "${CKPT_ROOT:-}" ]]; then
        printf '%s\n' "${CKPT_ROOT}"
        return
    fi
    DATASET="${DATASET:?需要 DATASET 或 CKPT_ROOT}" "${PY}" - <<'PYTHON'
import os
from config import load_config
from src.data.sid_switch import sid_suffix

data = load_config("sidreasoner")["data"]
category = data["categories"][os.environ["DATASET"]]
print(f"checkpoints/RecRL_Reasoning/{category}_stage3_rl_Qwen3-1.7B"
      f"{sid_suffix(data)}{os.environ.get('RL_SUFFIX', '')}")
PYTHON
}
