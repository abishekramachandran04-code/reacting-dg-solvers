#!/usr/bin/env bash
# Run from WSL: bash verification/run_all.sh [smoke|full]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 2
MODE="${1:-smoke}"
if [[ "$MODE" != smoke && "$MODE" != full ]]; then
  echo "usage: bash verification/run_all.sh [smoke|full]" >&2
  exit 2
fi
mkdir -p verification/results
if ! cmake -S . -B build -DCMAKE_BUILD_TYPE=Release; then exit 2; fi
if ! cmake --build build -j2; then exit 2; fi
if [[ ! -d .validation_deps/cantera ]]; then
  if ! python3 -m pip install --target .validation_deps -r verification/requirements.txt; then
    echo "Cantera dependency installation failed" >&2
    exit 2
  fi
fi
export PYTHONPATH="$ROOT/.validation_deps${PYTHONPATH:+:$PYTHONPATH}"
status=0
run_check() {
  local name="$1"
  shift
  echo "===== $name ====="
  if "$@" > "verification/results/${name}.log" 2>&1; then
    cat "verification/results/${name}.log"
  else
    cat "verification/results/${name}.log"
    echo "CHECK $name FAILED" >&2
    status=1
  fi
}
run_check ctest ctest --test-dir build --output-on-failure
run_check cantera_transport python3 tools/check_cantera_transport.py \
  cases/h2o2.yaml cases/h2o2.transport
run_check cantera_reactor python3 verification/compare_reactor.py
run_check cantera_flame_reference python3 verification/generate_flame_reference.py
if [[ -f verification/results/flame_reference.csv ]]; then
  run_check "numerical_${MODE}" ./build/reactive_verification "$MODE" \
    cases/h2o2.mech cases/h2o2.transport \
    verification/results/flame_reference.csv
  if [[ "$MODE" == full ]]; then
    run_check flame_resolved python3 verification/run_flame_resolved.py
    run_check flame_evolved_smoke python3 verification/run_flame_evolved.py --mode smoke
  fi
else
  echo "CHECK numerical_${MODE} SKIPPED: flame reference missing" >&2
  status=1
fi
echo "logs: $ROOT/verification/results/*.log"
exit "$status"
