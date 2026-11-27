#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
python_path="${COMBUSTION_PYTHON:-/mnt/e/DGFEM Combustion/.venv-adg/bin/python3}"
exec "$python_path" verification/timestepping/run.py "$@"
