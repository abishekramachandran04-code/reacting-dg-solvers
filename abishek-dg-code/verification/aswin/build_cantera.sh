#!/usr/bin/env bash
# A local C++ Cantera install; no sudo and no changes to Aswin's source.
set -euo pipefail
comparison_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
ct_cache="${XDG_CACHE_HOME:-$HOME/.cache}/dg-combustion-cantera-3.2.0"
ct_prefix="$comparison_root/verification/aswin/cantera-install"
if [[ -f "$ct_prefix/lib/pkgconfig/cantera.pc" ]]; then
  echo "Cantera C++ already installed at $ct_prefix"
  exit 0
fi
for dependency in git g++ mpicc mpicxx pkg-config; do
  command -v "$dependency" >/dev/null || { echo "Missing $dependency" >&2; exit 1; }
done
if [[ ! -f /usr/include/boost/version.hpp ]]; then
  echo "Install libboost-dev using: sudo apt install libboost-dev" >&2
  exit 1
fi
python3 -c 'import SCons' || { echo "Run python3 -m pip install -r verification/aswin/requirements.txt inside the venv" >&2; exit 1; }
mkdir -p -- "$(dirname -- "$ct_cache")"
if [[ ! -d "$ct_cache/.git" ]]; then
  git clone --depth 1 --branch v3.2.0 https://github.com/Cantera/cantera.git "$ct_cache"
fi
cd -- "$ct_cache"
python3 -m SCons build -j2 prefix="$ct_prefix" python_package=n f90_interface=n \
  hdf_support=n googletest=none example_data=no clib_legacy=yes doxygen_docs=no sphinx_docs=no \
  system_eigen=default system_sundials=default \
  system_fmt=default system_yamlcpp=default CC=mpicc CXX=mpicxx env_vars=HOME,PATH \
  debug=no "cxx_flags=-std=c++17 -include cstdint"
python3 -m SCons install
echo "Installed Cantera C++ at $ct_prefix"
