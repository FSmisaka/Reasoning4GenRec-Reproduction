#!/usr/bin/env bash
# SIDReasoner Stage 3 变体: 跨 Query CoT 多样性(LLM-Judge; 正确性 reward = OneRec-Think Rollout-Beam)
# 等价于 REWARD=rollout_beam INTER_DIV=1 INTER_DIV_METRIC=llmjudge bash scripts/sidreasoner/rl.sh,
# 前置: make <dataset>-sidreasoner-user-embed，Rollout-Beam 需修改版 verl fork。
# 默认在训练卡上启动 Judge；JUDGE_URL 可连接独立服务，JUDGE_AUTOSTART=0 可关闭自动启动。
set -euo pipefail
export REWARD=rollout_beam
export INTER_DIV=1
export INTER_DIV_METRIC=llmjudge
exec bash "$(dirname "$0")/rl.sh" "$@"
