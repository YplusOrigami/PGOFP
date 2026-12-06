#!/usr/bin/env bash
# Default: 45 CUDA runs on the first visible GPU, with eight concurrent workers.
# --plan writes resolved configs. --status lists the current matrix counts.
# --run --max-parallel N overrides concurrency for this invocation.
set -euo pipefail

PGOFP_LOCOMOTION_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [[ $# -eq 0 ]]; then
  set -- --run
fi
exec bash "$PGOFP_LOCOMOTION_ROOT/launch_mujoco_30k.sh" \
  --spec "$PGOFP_LOCOMOTION_ROOT/configs/experiment/locomotion_replay_action_beta_150k.yaml" "$@"
