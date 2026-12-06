#!/usr/bin/env bash
# No arguments: run the 15-job, 200k MPC suite on CUDA with three concurrent jobs.
# --plan: write configs only. --validate --device cpu: isolated short validation.
set -euo pipefail
RLHARNESS_DOUBLE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 ]]; then
  set -- --run
fi
exec bash "$RLHARNESS_DOUBLE_ROOT/launch_mujoco_30k.sh" \
  --spec "$RLHARNESS_DOUBLE_ROOT/configs/experiment/double_pendulum_mpc_beta_200k.yaml" "$@"
