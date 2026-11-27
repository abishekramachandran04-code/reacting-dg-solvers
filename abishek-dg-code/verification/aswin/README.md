# Coarse comparison with the supplied Aswin code

The solver now calls Cantera C++ directly. Defaults are HLLC/BR2, exact mass
and Aswin correction; pass `--schemes all` to run the four legacy spatial
combinations. Use a fresh results directory. See
[backend migration and build instructions](../../docs/CanteraBackend.md).


## Fixed-step LSERK2 speed comparison

`--fixed-dt 1e-9` makes our comparison solver use a fixed explicit timestep.
All automatic advection, diffusion and chemistry timestep calculations are
skipped, including the initial estimate. The final step is clipped to the
requested final time. A failed fixed step ends the run; it is not retried at
a smaller timestep. Omitting this option retains automatic timestep selection.
The option also works with the other selectable integrators.

Run one Aswin simulation and our selected spatial combinations, all
with RK2, the same 1024-cell degree-two mesh, four ranks and 1 ns steps to 1 us:

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source ../.venv-adg/bin/activate
run_dir="verification/results/premixed_lserk2_fixed_$(date +%Y%m%d_%H%M%S)"
bash verification/aswin/run_all.sh --cases premixed --corrections aswin \
  --time-integrators lserk2 --fixed-dt 1e-9 --aswin-dt 1e-9 \
  --premixed-cells 1024 --degree 2 --premixed-time 1e-6 --mpi-ranks 4 \
  --mass-matrix exact --limiter 0 --max-steps 2000 --output "$run_dir"
cat "$run_dir/premixed/timing.csv"
```

`timing.csv` records process and internal timings, step counts, timestep policy,
fixed timestep, chemistry-estimation time and process speedup versus Aswin.
The driver checks matching step counts when both codes use the same fixed
timestep. `chemistry_limit_seconds` must be zero for our fixed-step runs.
The process speedup includes startup, initialization and output; build,
preparation and plotting are excluded. Aswin source files are unchanged.
Final profile errors are still written to the comparison reports and plots.

## Chemistry-only implicit transport comparison

The driver now defaults to `--implicit-splits chemistry`: Arrhenius chemistry
is implicit; advection, viscosity, heat and molecular diffusion are explicit.
The previous mode remains `--implicit-splits coupled`. Pass
`--implicit-splits coupled,chemistry` to run both, keeping the same chemistry,
mesh, mass matrix, correction and final time. Each split uses its own timestep
estimate. `--diffusion-cfl 0.5` controls the explicit diffusion safety factor.
The estimate includes the selected mass, degree and SIPG/BR2 penalties; it is
a conservative frozen-coefficient bound, not an exact largest stable timestep.

For a comparison against Aswin and between both of our splits:

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source ../.venv-adg/bin/activate
run_dir="verification/results/premixed_split_comparison_$(date +%Y%m%d_%H%M%S)"
bash verification/aswin/run_all.sh --cases premixed --corrections aswin \
  --implicit-splits coupled,chemistry --mass-matrix exact --mpi-ranks 4 --degree 2 \
  --premixed-cells 1024 --premixed-time 1e-6 \
  --aswin-dt 1e-9 --cfl 0.15 --diffusion-cfl 0.5 --limiter 0 --output "$run_dir"
cat "$run_dir/premixed/timing.csv"
```

This is one Aswin run plus eight of ours. Use only `--implicit-splits chemistry`
for the four new runs. Use a fresh output directory: the manifest now records
the split, so old coupled results must not be resumed as chemistry results.
The report includes process and solver-step speedups versus the matching
coupled run and final profile differences between the two splits.

To reuse an existing premixed initial state and avoid repeating Aswin:

```bash
python3 verification/aswin/compare_splits.py \
  --saved-case verification/results/premixed_exact_1024cells_10us_20261008_073616/premixed \
  --final-time 1e-6 --ranks 4 --cfl 0.15 --diffusion-cfl 0.5 --max-steps 10000
```

The agent's short 20 ns check is saved in
`verification/results/chemistry_split_probe_20261009`: 1024 cells, degree 2,
4 MPI ranks, exact mass and Aswin correction, CFL 0.15. Solver-step speedups
were 1.269x (LF/SIPG), 2.263x (LF/BR2), 1.228x (HLLC/SIPG), and 2.323x
(HLLC/BR2), including the extra explicit-diffusion steps. There were zero
retries and the maximum pressure difference versus coupled was 0.000287 Pa.
These are short-run measurements, not a long-time performance guarantee.

For the implementation and small algebra/conservation checks, see
[ChemistryImplicit.md](../../docs/ChemistryImplicit.md).

## Original comparison and correction options

This runs Aswin's unchanged `src/reacting-parallel.cc` and the MPI solver in
`abishek-dg-code`. Each case has one Aswin run and LF/SIPG, HLLC/SIPG, LF/BR2 and
HLLC/BR2 runs under **both correction modes**: 27 runs for all three cases,
sequentially, four MPI ranks per run. Premixed alone is nine runs: one reference
and eight runs of ours. The Aswin source is unchanged.

## Correction comparison

`--corrections aswin,conservative` is the default. The two modes are:

- **aswin:** clip negative independent species densities at DG support nodes;
  nitrogen is the density remainder. Density, momentum and total energy are
  unchanged. Species cell averages can change. Negative nitrogen or invalid
  nodal thermodynamics rejects a step; no extra renormalization is inserted.
- **conservative:** preserve every species cell average while repairing negative
  species, then adjust the energy polynomial to preserve valid pre-repair face
  pressures. Preserve the cell energy average by redistributing the required
  energy adjustment inside the cell. Density and momentum are unchanged during
  species/pressure repair. Density or thermodynamic failures retain the existing
  conservative full-state fallback.

The `aswin` mode uses **nodal Gauss–Lobatto volume and wavespeed quadrature**,
because clipping at nodes does not remove undershoots between nodes. Those
undershoots would make our original overintegrated volume evaluations fail.
This matches where Aswin evaluates its states. Evolution mass is selected
separately by `--mass-matrix exact` (default) or `--mass-matrix lobatto`.
Our IMEX, diffusion and flux implementations are retained. Switching correction
also changes **volume quadrature**, so
it must not be interpreted as an isolated limiter experiment. These choices are
recorded in the manifest and each summary. Arbitrary-point output in the normal
solver also switches to support nodes in this mode.

For the conservative mode, at each valid support node compute
`E_target = rho [e(Y_repaired, p_old/(rho R_repaired)) + u²/2]`.
For degree at least two, let `b(xi)=4 xi(1-xi)` and set
`E_new=E_target-(mean(E_target)-mean(E_old))*b/mean(b)`.
The bubble vanishes at the faces and integrates to `2/3`, preserving face
pressure and the cell energy average. It can change interior pressure. Degree
one uses a constant redistribution, which preserves the energy average but
cannot preserve both face pressures simultaneously. Degree zero has no
subcell shape to repair. All degrees retain finite-point admissibility checks;
these are not an everywhere-positivity proof.

If an original node has no admissible pressure target, its repaired energy is
used as the provisional target before redistribution; available pressure targets
elsewhere are used. If the complete candidate violates
admissibility, only the energy adjustment is damped, with the energy average
still preserved. `pressure_skipped_cells`, `pressure_limited_cells` and
`min_pressure_factor` expose these fallbacks. Face pressure preservation is
conditional on a valid target and an undamped candidate. Pressure targets are
the current pre-repair pressures, not a fixed atmospheric pressure.

`--corrections species` retains the previous species-only conservative repair
for reproducing old behavior. For the normal serial or MPI `.prm` solver, add
`correction aswin`, `correction conservative` (default), or `correction species`.

### Run the requested premixed comparison

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source ../.venv-adg/bin/activate
bash verification/aswin/run_all.sh --cases premixed \
  --corrections aswin,conservative --mpi-ranks 4 --degree 2 \
  --premixed-cells 256 --premixed-time 1e-7 --cfl 0.15 \
  --output "verification/results/premixed_corrections_$(date +%Y%m%d_%H%M%S)"
```

All four LF/HLLC × SIPG/BR2 combinations run under each correction. To select
only one correction, pass `--corrections aswin` or `--corrections conservative`.
Use a fresh result directory: earlier manifests and directory layouts differ.

Only one-step smokes were run while adding these modes. With the saved
256-cell, degree-two premixed input, the initial averaged pressure error is
`0.000571 Pa` for Aswin mode and `19.0816 Pa` for the revised conservative mode
(previously `686.495 Pa`). The respective initial temperature errors are
`1.17e-10 K` and `0.869585 K`. Initial face jumps are below `8e-9 Pa` for both.
The conservative repair changed cell means by at most `2.17e-16` in scaled
error. These are initialization/smoke results, not final-time validation.

`pressure_traces_initial` and `pressure_traces_final` report unaveraged face
jumps and maximum pressure differences against the rounded, averaged reference.
`initial_correction_integral_change` reports integrated changes in our stored
conservative-component order: density, momentum, total energy, then independent
species. `positivity_attempts` includes rejected attempts as well as accepted
steps. Aswin mode may change species inventories; that is measured, not hidden.

The chemistry is **the supplied `mech/h2_sandiego.yaml`: 9 species and 21
reactions**, including its NASA-7 coefficients, exact Cantera molecular weights,
third-body efficiencies and Troe falloff. It is exported into separate comparison
data; existing `cases/h2o2.mech` is not replaced. Eight independent Cantera states
check thermodynamics and all chemical source terms before each solver run.

## Run in WSL

Use the existing project virtual environment, which already contains Cantera:

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source ../.venv-adg/bin/activate
python3 -m pip install -r verification/aswin/requirements.txt
bash verification/aswin/run_all.sh --output verification/results/aswin_coarse
```

`run_all.sh` builds both executables in this folder. If Cantera's C++ development
library is missing, it builds Cantera 3.2.0 locally first; the pip wheel alone
does not supply a C++ development installation. This is a one-time dependency
build, not simulation time. It requires git, g++, pkg-config and Boost headers
(the installed deal.II development package normally supplies the latter).
Sources are cached under `$HOME/.cache/dg-combustion-cantera-3.2.0`; the installation
is `verification/aswin/cantera-install`. No sudo is used. Dependency downloads
require Internet access. The original Aswin build directory and binary are not used.

Resume after interruption, using the same settings:

```bash
bash verification/aswin/run_all.sh --output verification/results/aswin_coarse --resume
```

Each completed solver run is retained. Failed partial runs are moved aside before
retry; no result directory is deleted. Every timestep is printed and logged.

## Cases and timestep choices

| Aswin ID | Case | Global cells | Degree | Final time |
|---|---|---:|---:|---:|
| 1 | Nonreacting acoustic perturbation | 64 | 2 | 10 microseconds |
| 0 | Uniform autoignition | 64 | 2 | 1 microsecond |
| 2 | Premixed flame from the supplied CSV | 256 | 2 | 0.1 microsecond |

The domain is `[0, 0.1]` m, as in the supplied input. Aswin takes cells **per rank**;
the runner writes 16, 16 and 64 respectively for four ranks. Our solver takes
64, 64 and 256 global cells. Degree 1, 2 and 3 are supported because these are the
degrees with hardcoded operators in Aswin's source.

Aswin retains explicit RK2 and its supplied **fixed `dt = 1e-9` s**. The source
has no automatic CFL controller. Our solver takes
`dt_adv = 0.15 h / ((2p+1) max(|u|+c))`, capped by the remaining time and optional
`--dt-max`; failed implicit steps are retried at half the timestep. These are
different timesteps and time schemes. The wrapper does not claim to discover
Aswin's maximum stable explicit step. Override with `--aswin-dt` if desired.

The acoustic and autoignition cases have viscosity/diffusion **disabled in
Aswin**. They are disabled in our matching runs too. Consequently SIPG and BR2
labels have identical physics for those cases; the flame exercises both.
WENO defaults off because the reference has no WENO. The selected correction is
always active; use `--limiter 1` to enable WENO explicitly.

The short uniform-reactor test may precede ignition. Its species changes and
temperature change are reported; it is not a complete ignition-delay validation.
Increase `--autoignition-time` in a fresh output folder if the changes are too small.

## Matching the actual initial and boundary data

1. Aswin runs first in a new result subdirectory, using copied input/CSV/YAML data.
2. The runner reads its **initial output** and averages coincident support points.
   Our driver imports the same nodal density, velocity, recovered temperature and
   mass fractions and reconstructs the conservative polynomial. This also captures
   the actual flame shift `x_start = 0.1 - CSV_grid.back()` and velocity frame.
3. Initial differences are measured separately. Eight-digit reference output and
   our positivity limiter can introduce differences; `initial_matched` reports
   whether their scaled maximum is below `1e-6`.
4. The supplied source copies states at the two exterior advection faces. Its
   `periodic=true` flag does **not** wrap the first/last ranks. The comparison uses
   copied exterior states too; normal solver runs retain characteristic boundaries.
5. For the flame, our ARK stages prescribe the same inlet density, temperature,
   zero velocity and composition and the same outlet pressure. Aswin copies its
   penultimate nodal density, velocity and composition to the outlet; the driver
   does the corresponding prescription. Outer viscous fluxes use the interior
   trace. The timestep/stage discretization and interior viscous scheme still differ.

No Aswin source is edited. Its initialization stores `rho*(e+u*u)`, while its
primitive recovery subtracts `u*u/2`. Importing the recovered initial output
captures that actual starting energy instead of silently correcting it.

## Supplied reference issue: acoustic width

The source declares `double ... length ...` but never assigns `length`; case 1
uses it in the Gaussian exponent. This is undefined behavior. The runner reports
this source issue and suppresses an acoustic accuracy verdict. It still attempts
the requested case and, when finite output exists, runs all four variants from
that same actual initial output. A missing/corrupt reference is reported as a
reference failure, and the other cases continue. A zero/incorrect pulse is not
evidence that the acoustic solver is correct. This needs resolution in the
reference before using case 1 as an acoustic validation standard.

## Results

Each case directory contains:

- `aswin/run.log`, raw `soln/` output, and normalized `initial.csv`/`final.csv`.
- Eight scheme directories (`aswin_lf_sipg`, `conservative_lf_sipg`, etc.)
  with every-step `history.csv`, initial/final profiles,
  `run.log`, timestep/retry counts, and integrated mass/energy in `summary.json`.
- `comparison.csv` / `comparison.json`: initial and final errors in density,
  velocity, temperature, pressure, total energy density and every species.
- `flow_comparison.png` and `species_comparison.png` overlays.
- `timing.csv` / `timing.json`: matching wall-clock measurements around each
  `mpirun` process, including startup, initialization, solve and output, excluding
  builds, data preparation and plotting. Speedup is Aswin process time divided
  by our process time. Solver-reported timers are also retained but have different
  boundaries, so they are not used for this speedup. Older saved runs can lack
  our process timer; that time is reported as unavailable rather than estimated.

Error `L1`, `L2` and `Linf` are respectively mean absolute error, RMS error and
maximum absolute error on the common support nodes. Relative errors use the
reference field norm. Trace species and velocities near zero can have large
relative errors; inspect absolute errors as well. The mesh includes both cell
endpoints; interface traces are averaged for these comparisons, as in Aswin's
output. Recovered reference energy and any reference integrals are based on
averaged, rounded output, not Aswin's original conservative coefficients.

Mass/energy changes in open-boundary cases can be physical boundary transport;
they are not automatically failures. Current transport retains our existing
mixture-averaged coefficients and mass diffusion correction. Aswin's code uses
Cantera transport directly and does not explicitly apply that correction. This
is recorded as a transport-model difference; flame discrepancies should not all
be attributed to truncation error.

No universal correctness PASS is issued from coarse cross-code agreement.
Execution failures, initial mismatches and field errors are recorded honestly.
Refinement and timestep reduction are the next checks if results differ.
`comparison_eligible` is false when the initial-state check fails or the
reference has the uninitialized acoustic-width issue. It is an input comparison
gate, not a correctness certificate.

## Historical checks before the two-mode comparison

Only one-step smokes were run, not the default comparison durations:

- 12 combinations of case/flux/viscous label were compared between one and four
  ranks (24 one-step solver executions). Maximum scaled difference was
  `1.33e-14`, and maximum temperature difference was `2.85e-13 K`.
- Eight Cantera chemistry/thermodynamic states passed: scaled source error
  `1.22e-14`, thermodynamic error `1.26e-12`.
- The three MPI unit smokes passed.
- The complete wrapper, including the rebuilt reference and plotting, finished
  all 15 one-step executions at `t = 1e-12 s`.

**The flame is not yet a clean coarse validation baseline.** The original
whole-state halving correction caused an initial temperature discrepancy of
`175.73 K` at 256 cells. With the species-focused conservative correction,
eight one-step smokes using the same saved reference data give `8.43202 K`
initial temperature error and `686.495 Pa` initial pressure error. Only two
cells need species repair; density, momentum and energy are unchanged. Maximum
scaled cell-mean change during initial repair is `1.36e-20`. One/four-rank final
profiles agree to `1.07e-13` in scaled error. The initial-match gate still fails:
this is an improvement, not a validated flame comparison. No new full-duration
comparison was run while implementing this change.

The correction preserves each species cell mean, checks the dependent nitrogen
remainder, and checks faces, support nodes, volume and wavespeed quadrature,
and a dense set of cell points. Degree-two polynomial extrema are recomputed
after repairs; arbitrary degrees receive finite-point checks, not a proof of
positivity everywhere. Minimal full-state scaling remains a fallback for
invalid density or thermodynamic states. Inadmissible means reject the step.
The composition strategy differs from unrestricted nodal clipping, which
changes species inventories. Initial mismatch is reported honestly.

`summary.json` includes `positivity_initial` and cumulative
`positivity_attempts` (including rejected timestep attempts), with repair counts,
minimum applied factors, maximum species undershoot and cell-mean change.

For the premixed case alone, keeping the previous mesh, time and CFL:

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source ../.venv-adg/bin/activate
bash verification/aswin/run_all.sh --cases premixed --mpi-ranks 4 --degree 2 \
  --premixed-cells 256 --premixed-time 1e-7 --cfl 0.15 \
  --output "verification/results/aswin_premixed_species_$(date +%Y%m%d_%H%M%S)"
```

Use a fresh folder after changing the solver; old manifests have different
source fingerprints. To repeat only the eight one-step correction smokes from
an existing reference run, use `python3 tests/run_premixed_positivity_smoke.py
--reference verification/results/aswin_coarse/premixed`.

A separate degree-one reference smoke aborted during initialization with a
Cantera NaN-energy error. No reference source was changed to conceal or repair
that failure. Degree two is the tested default. The degree-one/three options
reflect the source's nominal hardcoded operator support, not certification that
every reference configuration is sound.

For just the two reacting cases:

```bash
bash verification/aswin/run_all.sh --cases autoignition,premixed \
  --output verification/results/aswin_reacting
```

For an inexpensive wrapper smoke (one explicit step; not validation):

```bash
bash verification/aswin/run_all.sh --cases autoignition,premixed \
  --autoignition-cells 8 --premixed-cells 32 \
  --autoignition-time 1e-12 --premixed-time 1e-12 \
  --output verification/results/aswin_wrapper_smoke
```

For plotting/rechecking saved results without simulation, use
`python3 verification/aswin/run_comparison.py --analyze-only --output DIRECTORY`
with the same case/mesh/time flags as the original run.

## Mass matrix comparison

The driver accepts `--mass-matrix exact` (default) or `--mass-matrix lobatto`.
The latter assembles the same nodal Gauss–Lobatto evolution mass used in
Aswin's `assemble_mass_matrix()`, without modifying his source. Initialization
and reconstruction retain the exact L2 projection in both modes, so the
initial conserved polynomial is identical. Advection, chemistry, diffusion
and the diffusion part of the implicit preconditioner use the selected mass.
The standalone chemistry-stage helper uses the same source quadrature as the
chemistry residual. Other differences in viscous gradients and transport remain.

For degree two on a physical cell of width h, in left/middle/right nodal order:

```text
exact:    M/h = (1/30) [[4,2,-1], [2,16,2], [-1,2,4]]
lobatto:  M/h = diag(1/6, 2/3, 1/6)
```

With nodal quadrature for the RHS, the exact inverse mass amplifies the
highest Legendre mode by `(2p+1)/p` relative to the nodal mass, for p>=1.
For p=2 this is a factor of 2.5. Neither mass is intrinsically an implementation
error: the exact version defines a different spatial operator from Aswin's
collocated formulation. Matching mass alone is a controlled diagnostic, not
a guarantee of flame agreement.

Repeat the equal-timestep premixed run with the nodal mass:

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source ../.venv-adg/bin/activate
run_dir="verification/results/premixed_1us_lobatto_mass_$(date +%Y%m%d_%H%M%S)"
bash verification/aswin/run_all.sh --cases premixed --corrections aswin \
  --mass-matrix lobatto --mpi-ranks 4 --degree 2 \
  --premixed-cells 256 --premixed-time 1e-6 \
  --aswin-dt 1e-9 --dt-max 1e-9 --cfl 0.15 --output "$run_dir"
cat "$run_dir/premixed/timing.csv"
```

Use a fresh output folder. Manifests and per-run summaries record the selected
mass. For another control run, change only `--mass-matrix lobatto` to
`--mass-matrix exact` and the output folder name. The short
`reactive_mass_matrix_tests` executable checks analytic polynomial source
responses, unchanged projection and integrated source balance through degree 8.

## Dependency documentation

The local C++ build follows Cantera's official instructions:
[compilation requirements](https://cantera.org/stable/develop/compiling/compilation-reqs.html),
[configuration options](https://cantera.org/stable/develop/compiling/config-options.html),
and [C++ application linking](https://cantera.org/3.2/userguide/compiling-cxx.html).
