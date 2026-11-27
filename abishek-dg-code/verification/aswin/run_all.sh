#!/usr/bin/env bash
set -euo pipefail
comparison_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$comparison_root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
python3 -c 'import cantera, numpy, matplotlib' || {
  echo "Activate a venv and run: python3 -m pip install -r verification/aswin/requirements.txt" >&2
  exit 1
}
cantera_cmake=()
if [[ -f "$comparison_root/verification/aswin/cantera-install/lib/pkgconfig/cantera.pc" ]]; then
  cantera_cmake=("-DCANTERA_ROOT=$comparison_root/verification/aswin/cantera-install")
elif ! pkg-config --exists cantera; then
  bash verification/aswin/build_cantera.sh
  cantera_cmake=("-DCANTERA_ROOT=$comparison_root/verification/aswin/cantera-install")
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "${cantera_cmake[@]}"
cmake --build build --target reactive_aswin_comparison -j2
cmake -S verification/aswin/reference -B build-aswin -DCMAKE_BUILD_TYPE=Release "${cantera_cmake[@]}"
cmake --build build-aswin --target aswin_reference -j2
python3 verification/aswin/run_comparison.py "$@"
