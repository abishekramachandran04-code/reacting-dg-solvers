#!/usr/bin/env bash
set -euo pipefail

# Usage: bash verification/diagnostics/run_flame_momentum.sh [full|smoke] [output] [--resume]
task_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
task_project_root="$(cd -- "$task_script_dir/../.." && pwd)"
task_parent="$(cd -- "$task_project_root/.." && pwd)"
task_python="${DG_PYTHON:-$task_parent/.venv-adg/bin/python3}"
task_mode="${1:-full}"
task_output="${2:-verification/results/flame_momentum_$(date +%Y%m%d_%H%M%S)}"
task_extra=()
if (( $# > 2 )); then task_extra=("${@:3}"); fi
if [[ "$task_mode" != full && "$task_mode" != smoke ]]; then
  echo 'First argument must be full or smoke' >&2
  exit 2
fi
cd -- "$task_project_root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
cmake --build build-cantera --target reactive_balance_diagnostics -j2
"$task_python" -u verification/diagnostics/run.py \
  --case flame --mode "$task_mode" --ranks 4 \
  --degrees 0,1,2,3 --projections nodal \
  --chemistry-quadrature gauss --chemistry-gauss-points 0 \
  --flame-cells 1024 --flame-time 1e-5 --flame-dt 0 \
  --diagnostic-every-flame 100 --momentum-diagnostics \
  --output "$task_output" "${task_extra[@]}"
