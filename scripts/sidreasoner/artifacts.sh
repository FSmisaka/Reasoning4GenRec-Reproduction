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
