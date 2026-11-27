# Eight time integrators, current 1D baseline

The driver changes only time integration. HLLC with LF fallback, BR2, full
mass, nodal projection, quadrature-aware Aswin correction, GLL fluid and p+1
Gauss chemistry are common. It uses the frozen LiDryer ignition/PeleC flame
setup already tested; detonation is excluded. No reference solver is rerun.

From WSL:

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1

cmake -S . -B build-cantera -DCMAKE_BUILD_TYPE=Release
cmake --build build-cantera --target reactive_euler_1d reactive_reference_benchmark reactive_time_integrator_tests -j2

ctest --test-dir build-cantera -R '^time_integrators_(1|4)$' --output-on-failure
'/mnt/e/DGFEM Combustion/.venv-adg/bin/python3' verification/timestepping/check_mpi.py build-cantera

bash verification/timestepping/run_all.sh --mode smoke

# User-run full baseline; eight schemes per case, sequentially:
bash verification/timestepping/run_all.sh --mode full \
  --degrees 3 --ignition-cells 4 --ignition-ranks 1 \
  --flame-cells 512 --flame-ranks 4 \
  --output verification/results/time_integrators_baseline
```

Ignition is 200 microseconds; flame is 10 microseconds. The default advection
CFL is 0.15 and diffusion/explicit-chemistry safety factors are 0.5. Adaptive
macrostep selection excludes implicitly treated operators. Explicit split
chemistry subcycles; BDF uses internal adaptive steps. Implicit stability does
not establish temporal accuracy: repeat with `--dt-max VALUE` (halve VALUE)
or `--fixed-dt VALUE` on the same spatial setup before judging agreement.

All old selectors remain valid. New comparison names:

```text
lserk2
ssprk3
imex_chemistry
imex_coupled
strang_ssprk3_bdf
strang_ssprk3_lserk2
strang_imex_bdf
strang_imex_lserk2
```

`imex_chemistry` and `imex_coupled` are comparison-driver labels for
`--integrator imex --implicit-split chemistry|coupled`. Production case files
keep `time_integrator imex` and the existing `implicit_split` key. LSERK3/4
remain available in the solver; the requested comparison matrix has eight
members and does not include those extra schemes.

Filter with `--case ignition|flame`, `--schemes name,name`, or `--degrees 1,2,3`.
Full runs report ignition every 1,000 steps and flame every 100 steps, plus
the first/final step. Use `--ignition-progress-every 10000` for quieter ignition
output, or `--progress-every N` to override both cases. Smoke still reports every step.
The BDF defaults are rtol=1e-10 and atol=1e-15. Use `--bdf-rtol` / `--bdf-atol` to refine the internal BDF accuracy separately.
The optimized default `--chemistry-estimator cantera_bound` uses independent
point bounds when equivalent. It can allow larger explicit source steps;
`--chemistry-estimator cantera_bound_dg` retains the previous bound.
Use `--bdf-step-statistics` to collect internal CVODE step counts; production
omits the expensive per-reactor statistics map and reports that count as null.
See [implementation and numerical scope](../../docs/TimeIntegratorOptimization.md).
Use identical numerical settings plus `--output SAME_DIRECTORY --resume` to skip finished
cases; binary, source and reference hashes are checked. Incomplete cases
restart in a new attempt folder. This is a case restart, not a solution checkpoint.
Reporting intervals can change on resume, including when upgrading from the
previous reporting-only driver version; the previous settings/hashes are archived.

Outputs:

* `manifest.json`: commands, settings, status and hashes.
* Per case `history.csv`, `timesteps.csv`, `solver_steps.csv`, `status.json`.
* Initial and final full DG fields with both traces; `full_final_profile.npz`
  reconstructs 129 points per cell for comparisons.
* `REPORT.md`, `metrics.json`, `index.html` and two-dataset PNG plots. No PDFs.

For a short flame interval/smoke, no time-matched PeleC snapshot exists: plots
show DG initial/final and no PeleC error is claimed. At exactly 10 microseconds
they compare PeleC and one scheme/degree. Ignition compares against the
time-matched Cantera CV reactor. Smoke is an execution check, not validation.

PeleC retains its known bulk-viscosity/fitted-transport differences. Differences
from it are not assigned entirely to numerical error. Source estimator time
inside explicit splitting is included in source wall time, and also reported
separately; these quantities must not be summed twice. All macrosteps contribute
to timing totals; `solver_steps.csv` is sampled at the progress stride. BDF
work counts are sums over point/cell IVPs on rank 0, not numbers of fluid steps.

Rebuild plots without rerunning flows:

```bash
bash verification/timestepping/run_all.sh --analyze-only \
  --output verification/results/time_integrators_baseline
```
