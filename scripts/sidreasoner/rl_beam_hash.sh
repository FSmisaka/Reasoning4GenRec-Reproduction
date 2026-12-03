#!/usr/bin/env bash
# Stage 3: Rollout-Beam 正确性奖励 + Hash CoT 多样性。
set -euo pipefail
export REWARD=rollout_beam
export INTER_DIV=1
export INTER_DIV_METRIC=hash
exec bash "$(dirname "$0")/rl.sh" "$@"
