#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
build="${1:-build}"
ctest --test-dir "$build" --output-on-failure
python3 tests/run_mpi_smoke.py --binary "$build/reactive_euler_3d" --output "$build/mpi_smoke"
