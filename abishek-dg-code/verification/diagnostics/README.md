# Autoignition and premixed-flame diagnosis

Current defaults use `p+1` Gauss chemistry points and quadrature-aware Aswin
correction. The chemistry RHS, timestep estimator, implicit chemistry and
correction point set share the configured rule. The original support-node-only
policy remains `--correction aswin_nodal`. Explicit higher chemistry point counts
remain available. See [the implementation notes](../../docs/QuadratureCorrection.md).

To repeat only the p=3 flame on 256 and 512 cells with the updated defaults:

```bash
bash verification/diagnostics/run_flame_species_correction.sh full
```

The historical checks below describe the rules recorded in those older runs;
their archived results are not rewritten. The volume-quadrature launcher now
uses two chemistry points at p=1 by default, with an explicit
`--chemistry-gauss-points 6` option to repeat its older six-point setting.

## New-correction degree/refinement matrix

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
bash verification/diagnostics/run_correction_matrix.sh full
```

This runs 12 trajectories sequentially on four MPI ranks: p=1,2,3 with nodal
projection, autoignition on 4/8 cells to 200 microseconds, and flame on 256/512
cells to 10 microseconds. Both use the updated Aswin correction, `p+1` Gauss
chemistry, the current GLL fluid rule, full mass and adaptive LSERK2 at CFL
0.15. Autoignition is spatially homogeneous: its two meshes test uniform-state
preservation rather than resolution of spatial structure.

`smoke` runs exactly five steps per trajectory. Full trajectories are run only
by the user. Existing `--chemistry-gauss-points 10` overrides are not used.
The outer launcher writes `matrix.json`, `matrix_summary.json`,
`MATRIX_REPORT.md` and a PNG index in `index.html`; each child campaign keeps
all detailed diagnostics and provenance. Failures are recorded while the other
campaigns continue. Flame comparisons retain two curves per image: PeleC and
one DG degree. Ignition adds two-curve temperature/pressure histories against
Cantera; the separate metrics still report spatial nonuniformity.

An interrupted matrix can be resumed with the same output directory:

```bash
bash verification/diagnostics/run_correction_matrix.sh full \
  verification/results/correction_matrix_TIMESTAMP --resume
```

The executable and settings must match. To regenerate only the combined report:

```bash
../.venv-adg/bin/python3 verification/diagnostics/run_correction_matrix.py \
  --analyze-only --output verification/results/correction_matrix_TIMESTAMP
```

Handover smoke: all 12 cases completed exactly five timesteps on four ranks.
Chemistry point counts were 2, 3 and 4 for degrees 1, 2 and 3. Maximum logged
ignition temperature spread was 6.82e-13 K; no logged corrected probe was
inadmissible. Evidence is in
`verification/results/correction_matrix_20261103_085254/matrix_summary.json`.
No full matrix trajectories were run by the assistant.

## Full reconstructed fields instead of cell-centre-only plots

The pair plotter now defaults to `--sampling full`, reconstructing the saved
conservative polynomial and recovering its EOS state at 129 points per cell.
Both interface traces are retained and line segments are not joined across
element jumps. `--sampling centres` keeps the previous comparison option.
The matrix's basic error metrics now include all archived interior samples;
they are no longer restricted to cell centres.

For a denser assessment of a completed full matrix, including exact species
polynomial extrema, use this postprocessing-only command:

```bash
../.venv-adg/bin/python3 verification/diagnostics/analyze_full_matrix.py \
  verification/results/correction_matrix_TIMESTAMP
```

This does not advance or modify the solver. It writes `full_field/index.html`,
PNG pairs, montages, `FULL_FIELD_REPORT.md`, `full_field_metrics.json`,
reconstructed profiles and independent checks of any interior species
undershoots. The offline EOS uses the frozen Cantera mechanism's NASA-7 data
and validates recovery against the archived C++ states. Nonnegative quadrature
values do not guarantee a nonnegative polynomial between those points.

One launcher runs the full requested matrix: both cases, p=0,1,2,3, and L2
and nodal projection (16 trajectories). The normal HLLC/LF fallback, BR2,
full mass, direct Cantera and Aswin correction are retained. No limiter is
enabled. The dedicated executable reproduces the existing LSERK2 recurrence.

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source '/mnt/e/DGFEM Combustion/.venv-adg/bin/activate'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1

cmake -S . -B build-cantera -DCMAKE_BUILD_TYPE=Release
cmake --build build-cantera --target reactive_balance_diagnostics -j2

python3 -u verification/diagnostics/run.py \
  --case both --mode full --ranks 4 \
  --degrees 0,1,2,3 --projections l2,nodal \
  --ignition-cells 4 --ignition-time 2e-4 \
  --flame-cells 1024 --flame-time 1e-5 --flame-dt 1e-10
```

Autoignition uses the current adaptive minimum and runs through ignition to
200 microseconds. The command uses four cells, matching the earlier
higher-degree autoignition setup; eight is the driver's default.
`--ignition-cells 32` reproduces the mesh of the recent p=0 control.
The flame uses the same 1024-cell / 10-microsecond setup and fixed 0.1-ns step
as the recent comparison: about 100,000 steps for each of its eight variants.
Runs execute sequentially. This is an instrumented campaign, not a speed test.

For a separate adaptive flame-only campaign, use `--case flame --flame-dt 0`.
The existing minimum of advection, diffusion and chemistry limits is then
recomputed each step (CFL 0.15, diffusion safety 0.5, chemistry safety 0.5).
Use a new output directory when changing fixed/adaptive mode. No C++ rebuild
is needed solely to use this already supported adaptive branch.

`--mode smoke` executes exactly five accepted steps per trajectory at the
requested mesh sizes. It does not establish accuracy or reproduce ignition.
Use the intended flame mesh for Gauss controls: coarsening a steep flame to
32 cells can create inadmissible species between support nodes before step 1.

## Time-integrated Gauss chemistry control

`--chemistry-quadrature gauss` changes the chemistry source in **every actual
LSERK stage**, retaining the full mass matrix and all other operators. The
default remains `gll`, reproducing the original diagnostic trajectories.
Automatic Gauss point count is `2*p+4`; override with
`--chemistry-gauss-points N` for quadrature convergence checks. Arrhenius
sources are nonpolynomial, so a finite point count is not an exact integral.
Inadmissible Gauss-point states fail with the cell and coordinate reported;
there is no silent clipping or fallback to GLL at these points.

Run the new 16-case campaign (adaptive timesteps in both cases):

```bash
python3 -u verification/diagnostics/run.py \
  --case both --mode full --ranks 4 \
  --degrees 0,1,2,3 --projections l2,nodal \
  --chemistry-quadrature gauss \
  --ignition-cells 4 --ignition-time 2e-4 --ignition-dt 0 \
  --flame-cells 1024 --flame-time 1e-5 --flame-dt 0 \
  --diagnostic-every-ignition 100 --diagnostic-every-flame 100
```

The completed original-quadrature campaigns remain the baseline. Use a new
output directory; resume requires identical binary, quadrature and settings.
The terminal prints `CHEMISTRY EVOLUTION quadrature=gauss` for each trajectory.
Manifest, commands and report record the selection. Frozen stage 10/11 files
retain `chemistry_current` meaning **original GLL source**, and
`chemistry_gauss_difference` meaning **Gauss minus GLL**, in either mode.
Physical stage 0/1 budgets always contain the source actually advanced.

## What is recorded

### Nodal flame momentum campaign

```bash
bash verification/diagnostics/run_flame_momentum.sh
```

This runs p=0,1,2,3, nodal projection only, four MPI ranks, 1024 cells,
10 microseconds, LSERK2 and adaptive CFL 0.15 / diffusion 0.5 / chemistry 0.5.
Chemistry uses Gauss quadrature in actual evolution. `smoke` as the first
argument requests exactly five accepted steps at the same mesh size.
A second argument fixes the output directory; a third `--resume` recovers a
campaign with the same executable and settings.

The diagnostic accumulates **every RK stage**, not a trapezoidal integral of
sparsely saved instantaneous rates. `momentum_probes.csv` contains the initial
state, accepted states and cumulative density/momentum contributions at the
left acoustic wave, flame and right wave. Both DG traces are recorded for
probes exactly on an element face. Profiles at the initial state, approximately
1/2/5/10 microseconds, and the final state retain nodes and cell centres.
Before taking a step, `operator_split_check.csv` checks the central force
operators on constant states and a linear-density, constant-temperature,
constant-velocity field. Interior cells must reproduce the analytic pressure
and convective gradients. This avoids relying on a remainder-closure identity
alone to validate the force decomposition.

The exact bookkeeping identities are
`m - m0 = I_advection + I_viscous + I_chemistry + I_correction` and its density
counterpart. Advection is additionally decomposed into central-face convective
and pressure operators plus the residual needed to recover the actual HLLC/LF
operator. This decomposition is a stated diagnostic convention, not a unique
HLLC pressure split; the interface remainder includes numerical flux effects
and floating-point cancellation. It is not intrinsically a positive
dissipation measure.

`du_*` columns use the exact finite identity
`u-u0 = (m-m0)/rho - u0*(rho-rho0)/rho`, with each integrated momentum
contribution divided by the current density. They are algebraic contributions
to the velocity change, not independently integrated accelerations.
`momentum_checks.csv` verifies the density, momentum, split and velocity
closure at every recorded snapshot across all cells' nodes/centres. Integration
continues only while closure remains below 1e-8 in the respective SI units.

This mode saves compact cumulative budgets instead of the large per-stage
`budget_*.csv` files. The numerical update is unchanged. The report and JSON
include signed force contributions and correction changes. After a completed
10-microsecond run, the launcher writes only PNG comparisons under
`nodal_pairs/`: one PeleC curve and one degree per figure, pressure and velocity,
full domain and 14-17 mm. No PDF is created.

To plot those pairs from an existing completed campaign:

```bash
python3 verification/diagnostics/plot_flame_pairs.py verification/results/CAMPAIGN
```

- `projected.csv`, `initial.csv`, `final.csv`: separate projection, initial
  correction and final raw conservative-polynomial profiles. EOS values use a
  signed extension for diagnosis; negative species and invalid states remain
  flagged. No negative values are silently removed from the output.
- `states.csv`: temperature/pressure extrema, node and center pressures,
  invalid samples and nonconstant conservative-mode magnitude before RHS,
  before correction and after correction at selected RK stages.
- `modes.csv`: maximum absolute amplitude per conservative component and
  Legendre mode, across cells, at those events.
- `uniform_check.csv` (ignition): initial conservative-state error, chemistry
  source error versus the point reactor, and advection/diffusion residual norms.
- `mode_probe.csv` (ignition): an instantaneous small highest-mode species
  perturbation. Current full-mass/GLL source amplification is compared with a
  sufficiently resolved Gauss source projection. The perturbed state is never
  advanced and does not modify the actual trajectory.
- `budget_STEP_STAGE.csv`: raw conserved states, each conservative RHS
  component, each operator's pressure-rate contribution, their sum and its
  additivity error. Stages 0 and 1 are the physical pressure budget. Flame
  components are advection, stress/viscous work, Fourier heat conduction,
  species diffusion INCLUDING enthalpy transport, and chemistry.
- Budgets with stage 10/11 are **frozen-state Gauss chemistry probes**:
  `chemistry_current + chemistry_gauss_difference` equals the Gauss chemistry
  result. These files do not represent the full physical RHS or an alternative
  time-integrated solution. Strictly inadmissible Gauss samples reject that
  probe; the baseline trajectory continues and the failure location is logged.
- `clipping.csv`: maximum before/after clipping pressure change and its
  location at sampled stages, including counts of unavailable raw EOS samples.
- `correction_mass.csv`: signed and accumulated absolute cell-mean species
  inventory changes from correction at **every** correction, including N2
  closure. Units are kg per square meter for the 1D unit-area domain.
- `inventory_balance.csv`: projected inventory, final inventory, accumulated
  RK RHS change, correction change and bookkeeping closure per component.
  This reconciles the numerical updates. An open-domain inventory change
  alone is not a physical conservation defect; boundary fluxes matter.
- `timesteps.csv`: accepted dt and the computed advection, diffusion and
  chemistry restrictions at diagnostic times.
- `checks.csv`: finite-difference verification of the pressure chain rule,
  stress+heat+species residual superposition, and Gauss probe failures.
- A failed RHS/correction saves `failure_rhs_state.csv` or
  `failure_before_correction.csv`, rather than losing the troublesome state.

Budget state components are U0=rho, U1=rho*u, U2=rho*E, U3 onward are the
independent species densities in the frozen mechanism order; N2 is dependent.
Budget files include all element support nodes plus the midpoint, so they
retain complete DG polynomials and the residuals needed for replay. Snapshots
are kept directly, avoiding slow per-file compression on Windows-mounted drives.
Older compressed CSV.gz snapshots are also readable. The manifest records input
and source provenance and points to each run's log and status.

The first five steps and the final step are fully sampled. Other snapshots
occur every 100 ignition steps and 1000 flame steps by default. Change these
with `--diagnostic-every-ignition` / `--diagnostic-every-flame`. Correction
inventory accumulation runs at every stage, irrespective of output stride.
The first logged departure is bounded by this sampling interval; it is not
claimed to be the first machine instruction that introduced an error.

## Interpretation

The pressure rate is computed by the exact ideal-mixture chain rule using
variable cv and species formation energies, and checked against finite
differences. Large individual operator rates can cancel. A large chemical
pressure contribution alone is not evidence of a chemistry defect. The
constant-pressure input flame is also not an exactly stationary solution of
every compressible discrete operator.

The report separates initial representation error, raw pressure evolution,
quadrature sensitivity and clipping. It does not label a shared pressure
projection peak as an evolution instability. Reactor errors use interpolation
of the existing sampled Cantera reference; no 1-microsecond flame profile is
compared against a saved 10-microsecond reference.

The launcher writes `summary.json`, `REPORT.md` and per-run diagnostic plots
under `verification/results/balance_diagnostics_*`. Failed variants are
recorded and the remaining matrix continues. To regenerate reports:

```bash
python3 verification/diagnostics/analyze.py verification/results/balance_diagnostics_TIMESTAMP
```

To continue an interrupted campaign, repeat the same options with
`--output verification/results/balance_diagnostics_TIMESTAMP --resume`.
Completed variants are skipped; incomplete attempts are preserved and rerun
in a new attempt folder. The binary must match the recorded one.
If the solver finished but the old launcher was interrupted during compression,
resume recovers completion from status.json and final.csv and skips that case.

## Handover checks

The 16-case matrix passed exactly five steps per case on four ranks. The
instrumented p=2 nodal flame trajectory matches the existing benchmark at
support nodes: rho/rhoE/species were identical, maximum pressure difference
4.37e-11 Pa and temperature difference 4.55e-13 K. Transport regression tests
passed. Maximum stress+heat+species residual superposition error was
1.41e-13 relative; the pressure chain-rule finite-difference error was
3.14e-10 relative. The controlled source probe measured highest-mode gains
1, 3, 2.5 and 2.3333 for current quadrature, and approximately 1 for Gauss.
These are execution/operator checks, not full ignition/flame diagnoses.
Evidence: `verification/results/balance_diagnostics_20261101_060306_108636/CHECKS.json`.

## p=1 fluid-volume quadrature experiment

Run the isolated premixed-flame comparison with:

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
bash verification/diagnostics/run_flame_volume_quadrature.sh full
```

This rebuilds only the diagnostic executable, then runs two p=1 nodal cases
on four MPI ranks and 1024 cells to 10 microseconds. The control retains
two-point GLL advection/diffusion volume integration; the experiment uses six
Gauss points. Both use six-point Gauss chemistry, exact mass, LSERK2,
HLLC/LF fallback, BR2, Aswin correction and adaptive timesteps with CFL 0.15.
No bulk-viscosity model is added. Chemistry, thermodynamics, projection,
species correction and face flux formulas are unchanged. Diffusion timestep
sampling follows the selected fluid volume rule. Existing constructor callers
retain their original rule; the option is exposed by this diagnostic driver.

The `smoke` mode uses 64 cells and exactly five timesteps per rule, with no
comparison to PeleC's saved 10-microsecond profile. Only the user should run
the full comparison. Optional script arguments after the output directory are
passed to the Python launcher, for example:

```bash
bash verification/diagnostics/run_flame_volume_quadrature.sh full \
  verification/results/flame_volume_p1 --resume
```

Resume requires the same settings and executable; completed cases are skipped.
Each rule has its own campaign directory, diagnostic ledgers, status and log.
`frozen_rhs.csv` records the initial nodal advection, diffusion and chemistry
residuals. The comparison requires byte-identical projected/initial fields,
identical initial chemistry residuals, and conservative integrated differences
between the two fluid volume rules. Momentum accounting checks run in both.

The combined `volume_quadrature_summary.json` and `VOLUME_QUADRATURE_REPORT.md`
record pressure errors at endpoints, midpoints and dense interior samples,
plus timings and reference errors. Full runs produce `index.html` and PNGs
in `current/nodal_pairs` and `gauss/nodal_pairs`. Each PNG has exactly two
curves: PeleC and the corresponding DG p=1 result. No PDF is generated.
The PeleC bulk-viscosity/fitted-transport differences remain; this experiment
tests quadrature sensitivity and does not claim complete model matching.

Handover smoke: both rules completed exactly five timesteps on 64 cells and
four MPI ranks. Initial/projected CSVs and the frozen chemistry RHS were
identical. Momentum split/closure and integrated fluid-residual invariance
checks passed. Evidence:
`verification/results/flame_volume_quadrature_20261102_113041/volume_quadrature_summary.json`.
This coarse execution check does not establish whether the 1024-cell peak
improves, and its wall timings are not a performance comparison.

To regenerate only the combined report from completed campaigns:

```bash
../.venv-adg/bin/python3 verification/diagnostics/run_flame_volume_quadrature.py \
  --analyze-only --output verification/results/flame_volume_p1
```
