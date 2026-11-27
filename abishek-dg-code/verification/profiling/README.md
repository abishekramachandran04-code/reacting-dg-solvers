# Comparing solver profiles

This builds instrumented copies of our comparison runner and the supplied
Aswin source in `build-profile/generated`. Production sources, numerical
algorithms and executables are untouched. The copied sources have recorded
SHA-256 hashes. Both solvers use the same saved premixed mesh, four ranks,
explicit midpoint and fixed 1 ns timestep. Our exact mass is retained.

The profiling window excludes initialization, final output and per-step
logging. By default two warmup steps precede the measured window.

## Build

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source ../.venv-adg/bin/activate
cmake -S verification/profiling -B build-profile -DCMAKE_BUILD_TYPE=Release
cmake --build build-profile --target ours_profile aswin_profile ours_callgrind aswin_callgrind -j2
```

The installed Valgrind headers/library tools are required. No `perf` kernel
permissions are needed. Profiling targets use Release optimization, debug
symbols and frame pointers. Native function timing probes are compiled out of
the separate `*_callgrind` targets.

## Native function timings and call counts

```bash
python3 verification/profiling/run_profiles.py \
  --saved-case verification/results/premixed_lserk2_fixed_20261009_133948/premixed \
  --mode native --steps 100 --warmup 5 --repeat 3 --baseline-check
```

`function_timings.csv` and `profile_summary.json` report per-rank/per-step
inclusive and exclusive wall time and call counts. Inclusive timings overlap
with child functions; use exclusive times when adding categories. MPI wait
and global reduction times are measured directly. All four ranks are reported.
Species NASA evaluation counters do not have individual wall timers.

Native probes have overhead, particularly in short functions. They diagnose
cost distribution; use production timing results for overall speed claims.
The optional baseline check compares every saved final field to production on
the same short trajectory. Aswin comparisons cover its rounded output;
our comparison covers the full-precision nodal CSV.

## Instruction counts and allocation costs

```bash
python3 verification/profiling/run_profiles.py \
  --saved-case verification/results/premixed_lserk2_fixed_20261009_133948/premixed \
  --mode callgrind --schemes lf_sipg --steps 2 --warmup 2 --repeat 1 \
  --profile-rank 3 --baseline-check
```

This keeps four MPI ranks but runs Callgrind on one rank at a time to limit
memory use. Rank 3 contains the flame; repeat with `--profile-rank 0` to examine
an unburned partition. Do not extrapolate one rank's instruction distribution
to all ranks. The remaining ranks run without instruction instrumentation.
Callgrind collection starts and stops at the same RK-step window in both codes.

`callgrind_self.txt` and `callgrind_inclusive.txt` show costs in application,
Cantera, deal.II, math, allocation and MPI functions. The raw dump retains the
call graph and source-line counts. `profile_summary.json` reports executed
instructions, not elapsed CPU time or cycles. Instruction counts are exact for
the measured compiled trajectory, but do not directly give speed ratios.
Callgrind changes scheduling and MPI waits; its run wall times are not speed
benchmarks. Use the native runs for MPI waiting and rank imbalance.

The reporter selects the dump labelled `Client Request: solver_steps` and
checks that its summary, totals and sum of exclusive costs agree. It ignores
the program-termination dump: Callgrind 3.26 can leave a wrapped summary in
that dump after collection is stopped. Existing runs can be repaired with the
report command below, without rebuilding or running a simulation.

Outputs go into fresh timestamped folders in `verification/results`.
Re-analyze a saved profile without running a solver:

```bash
python3 verification/profiling/report_profiles.py verification/results/PROFILE_FOLDER
```
