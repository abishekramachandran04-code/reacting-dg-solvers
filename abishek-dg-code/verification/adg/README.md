# ADG paper benchmarks for the current serial solver

These drivers exercise the **existing** reacting Navier–Stokes DG operator,
NASA-7 ideal-gas thermodynamics, Arrhenius chemistry, mixture-averaged transport,
SIPG/BR2, compact WENO, and IMEX ARK3 integrator. Advection stays explicit;
chemistry and viscous/molecular transport stay implicit. The implementation adds
benchmark initialization, output, and analysis. No Soret or Stefan–Maxwell model
has been added. The production implementation now follows the step-67
Newton–GMRES and reusable ARK-storage organization; see
`../../docs/Step67PerformanceAdaptation.md` for the implementation mapping.

The reference is the synchronous **SA** solution in *An asynchronous
discontinuous Galerkin method for combustion simulations*, Arumugam and Aditya,
[arXiv:2501.01747v1](https://arxiv.org/abs/2501.01747).
`paper_reference.json` records the published values and missing inputs.
The two examples are not fully specified numerical reference datasets:
autoignition profiles are printed figures; detonation supplies scalar targets.
Consequently, numerical health, measured propagation, and paper differences are
reported separately. A run completing does not establish solver correctness.

## WSL commands

Run from the project root. These commands are provided for you to execute;
the new target, scripts, and benchmark runs have not been compiled or executed
as part of this change.

```bash
cd '/mnt/e/DGFEM Combustion'

# Debian/Ubuntu: install the virtual-environment support once if missing.
sudo apt update
sudo apt install python3-venv

python3 -m venv .venv-adg
source .venv-adg/bin/activate
python3 -m pip install -r verification/adg/requirements.txt

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target reactive_adg_benchmark -j2

# Short execution check for BOTH cases, including implicit transport/chemistry.
python3 verification/adg/run_benchmarks.py --mode smoke

# Full physical times at the paper's mesh sizes/degrees, using current physics.
python3 verification/adg/run_benchmarks.py --mode baseline --resume
```

If deal.II is not discovered automatically, pass your existing
`-DDEAL_II_DIR=...` configuration to CMake. Use Python 3.10 or newer.
The Python packages are used for reference preparation and analysis; C++ still
uses the supplied `.mech` and `.transport` files at runtime.

### Missing ensurepip / externally managed environment

If creation fails with `ensurepip is not available`, install the versioned venv
package named in that error (for Python 3.14: `python3.14-venv`). An unsuccessful
creation also leaves no activation script; the following system `pip` invocation
then reports `externally-managed-environment`. Recreate the same venv after
installing its support package. Do not use `--break-system-packages`.

For the reported Python 3.14 environment, this recovery block uses the venv's
interpreter explicitly and stops the command chain if a step fails:

```bash
cd '/mnt/e/DGFEM Combustion' &&
sudo apt update &&
sudo apt install python3.14-venv &&
python3 -m venv .venv-adg &&
.venv-adg/bin/python3 -m pip install --upgrade pip &&
.venv-adg/bin/python3 -m pip install -r verification/adg/requirements.txt &&
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release &&
cmake --build build --target reactive_adg_benchmark -j2 &&
.venv-adg/bin/python3 verification/adg/run_benchmarks.py --mode smoke
```

Once smoke succeeds, run the baseline with
`.venv-adg/bin/python3 verification/adg/run_benchmarks.py --mode baseline --resume`.
Cantera 3.2 provides Python 3.14 packages; see its
[Pip installation documentation](https://www.cantera.org/dev/install/pip.html).

The full serial detonation (2000 cells, degree 2, coupled implicit stages)
can be expensive. To examine physical evolution on a cheaper mesh first:

```bash
python3 verification/adg/run_benchmarks.py --case detonation --mode baseline \
  --det-cells 250 --resume
```

This is a coarse diagnostic, not a resolved detonation validation. Smoke mode
uses 16 degree-1 cells for autoignition and 32 degree-1 cells for detonation,
both to only `1e-9 s`. It cannot measure ignition or a mature detonation.

Run either case or both existing diffusion discretizations:

```bash
python3 verification/adg/run_benchmarks.py --case autoignition --mode baseline --resume
python3 verification/adg/run_benchmarks.py --case detonation --mode baseline --resume
python3 verification/adg/run_benchmarks.py --mode baseline --methods sipg,br2 --resume

# Print preparation/solver commands without running them.
python3 verification/adg/run_benchmarks.py --mode baseline --dry-run
```

## 1. Gaussian-hotspot autoignition: Section 5.1 / Figure 4

| Quantity | Paper | Driver baseline |
|---|---|---|
| Mixture | H2/air, equivalence ratio 0.4895 | Same phi; explicit N2/O2 mole ratio 3.76 |
| Background / peak temperature | 600 / 1200 K | Same |
| Domain | 5 mm from the plotted horizontal axis | `[0, 0.005] m` |
| Boundary | Periodic | Existing periodic DG faces, including transport |
| Mesh / degree | 128 / 1 | Same |
| Inviscid flux | LF | Existing local LF |
| Snapshot time | `1.4e-4 s` | Same |
| Chemistry | Li et al. 2004; 9 species, 21 reactions | Supplied 10 species, 29 reactions |
| Initial pressure | Not stated | **101325 Pa assumption** |
| Gaussian width | Not stated | **sigma = 0.25 mm assumption** |
| Initial velocity | Not stated explicitly | **0 m/s assumption** |

The temperature field is

\[
T(x)=600+600\exp\!\left[-\frac{(x-L/2)^2}{2\sigma^2}\right].
\]

The initial mole amounts are `H2:O2:N2 = 2*phi:1:3.76`. They are converted to
mass fractions using the actual runtime molecular weights. With uniform
initial pressure, `rho(x)=p0/[R(Y) T(x)]`. Conservative variables are projected
with the existing quadrature/projection routines before the existing positivity
and WENO safeguards are applied.

Change the unspecified inputs explicitly, without changing solver physics:

```bash
python3 verification/adg/run_benchmarks.py --case autoignition --mode baseline \
  --auto-pressure 101325 --hotspot-sigma 0.00025 --nitrogen-oxygen 3.76 --resume
```

The report includes the first `Tmax=1500 K` crossing (a chosen diagnostic,
not a paper definition), total H2 consumption, two 1500 K front positions,
mirror symmetry errors, HO2, and periodic conservation. Profiles include all
species, velocity, pressure, temperature, density, total energy density and
volumetric heat release

\[
\dot q=-\sum_k h_k(T)\dot\omega_k
\quad[\mathrm{W/m^3}],
\]

where `h_k` is mass-specific enthalpy and `dot(omega)_k` is the production
mechanism's mass source. This is a diagnostic; it does not add an energy source
to the conservative energy equation that already includes formation energy.
Plots show the six Figure 4 profile quantities, plus diagnostic Fourier spectra.
The spectra use the uniformly sampled output grid and are not a claimed
reproduction of the paper's spectral normalization.

### Numerical comparison to Figure 4

No tabulated SA profiles are included in the PDF. Without digitized data the
code reports `NO_TABULATED_PAPER_PROFILE`; use the generated profile plots for
visual comparison with Figure 4. It does not manufacture a reference curve or
declare numerical agreement with that figure.

For RMS and maximum absolute differences, digitize the **SA** curves and supply
a CSV with increasing `x_m` in metres and any of these columns in SI units:

```text
x_m,time_s,u_m_per_s,p_Pa,T_K,qdot_W_per_m3,Y_H2,Y_HO2
```

`time_s` is optional; if supplied, it must be `0.00014`. All profile columns are
optional, and blank values are permitted for individually missing samples.
Convert axes from mm/kPa/etc. to the stated SI units. Only overlapping finite
samples are compared; the simulated profile is interpolated at those positions.

```bash
python3 verification/adg/run_benchmarks.py --case autoignition --mode baseline \
  --resume --auto-reference /absolute/path/figure4_SA.csv
```

Digitization uncertainty and the unspecified pressure/width must be considered
when interpreting those differences. Supplying a curve does not remove the
current mechanism difference.

## 2. H2/O2/Ar detonation: Section 5.2 / Table 2

| Quantity | Paper | Driver baseline |
|---|---|---|
| Initial mole ratio | H2:O2:Ar = 2:1:7 | Same |
| Initial pressure | 6670 Pa | Same |
| Initial temperature | 298 K | **300 K explicit variant** |
| Domain | 200 mm | Same |
| Mesh / degree | 2000 / 2 | Same |
| Inviscid flux | HLLC | Existing HLLC |
| Limiter | Standard WENO | Existing compact subcell WENO |
| Boundary | Supersonic outflow at both ends | Existing characteristic reference states; zero transport flux at both ends |
| Chemistry | Westbrook 1982; 9 species, 34 reactions | Supplied 10 species, 29 reactions |
| Initialization | Frozen CJ normal shock near the left end | Current-model CJ frozen shock at **10 mm assumed position** |
| Final time | Figure snapshot times not stated | **90 microseconds selected observation interval** |

The unchanged runtime NASA intervals have a common lower limit of 300 K.
The preparation tool rejects `--det-temperature 298` for the supplied mechanism.
It neither extrapolates those intervals nor silently changes the requested state.

Paper **SA** scalar targets are:

| Observable | Reference |
|---|---:|
| Detonation speed | 1610 m/s |
| von Neumann pressure | 173330 Pa |
| von Neumann temperature | 1889.8 K |

### Initial shock preparation

The runner prepares the shock once with `prepare_detonation.py`. This helper
solves an independent ideal-gas equilibrium CJ problem using Cantera and SciPy,
then solves a frozen normal shock at that speed. It does not run DG or depend on
SDToolbox. Its nonlinear residuals are saved and a second perturbation checks
the equilibrium sound-speed derivative. This newly written helper is itself
unexecuted and should be reviewed if its checks fail.

For upstream state `(rho0,p0,h0)`, trial speed `D`, and equilibrium product state
`(rho,p,h)`, the shock-frame downstream speed is `w=rho0*D/rho`. The equations are

\[
p+\rho w^2=p_0+\rho_0D^2,\qquad
h+\tfrac12w^2=h_0+\tfrac12D^2,\qquad
w=c_{eq}.
\]

`c_eq^2=(dp/drho)_(s,equilibrium)` is evaluated by pressure perturbations with
equilibrium restored at constant entropy. Cantera's ordinary `sound_speed` is
the frozen sound speed and is not substituted into the equilibrium CJ condition.
At the resulting speed, the first two equations are solved again holding the
reactant composition fixed to obtain the von Neumann state. Its laboratory
velocity is `u_vN=D-w_vN`. The left slab is this frozen post-shock state, and the
right slab is quiescent reactants. No equilibrium products or artificial heat
source are imposed behind the shock; the existing chemistry evolves the slab.

The helper explicitly matches the runtime molecular weights and NASA-7
coefficients. Element weights are inferred from the runtime species and passed
to Cantera **in memory** using its
[YAML element definitions](https://www.cantera.org/3.2/userguide/creating-mechanisms.html#elements).
This avoids version-dependent default argon weights changing the initial shock.
Input mechanism, transport, and YAML files are not rewritten. The helper expects
the supplied YAML structure without a top-level custom `elements` section.

The C++ driver independently checks the shock's mass, momentum, and energy jumps
against the production thermodynamics. Projection quadrature is split at the
initial discontinuity, including when it lies inside a cell.

To inspect the preparation separately:

```bash
python3 verification/adg/prepare_detonation.py \
  --output verification/results/adg/manual_cj_state.txt
```

### Measurement and interpretation

The leading front is detected as the rightmost falling crossing of
`p0 + 0.25*(p_vN_reference-p0)`. A line is fitted to its trajectory between
**40 and 150 mm**, away from initialization and the right boundary. At least
five samples and at least `max(10 cells,10 mm)` travel are required. The report
includes fitted speed, regression uncertainty, R-squared, and early/late speeds
when at least ten samples are present. `PROPAGATION_MEASURED` additionally
requires positive speed, R-squared at least 0.98, no backwards displacement
larger than one cell, and at most 5% early/late speed difference when available.

Pressure is estimated as the maximum sampled pressure in the eight-cell window
behind that front. Temperature is sampled at that pressure maximum. Their
means and standard deviations over the fit interval are reported. These are
**numerical peak estimates**, not guaranteed resolved von Neumann limits;
limiter smearing, viscous structure, ringing, and the window width can affect
them. Mesh refinement is necessary before interpreting agreement/disagreement.
Signed percent errors are supplied against both the paper table and the
independent **current-model** CJ/frozen-shock reference.

Change the observation time or fit window if the wave has not settled, while
keeping its right end clear of boundary interactions:

```bash
python3 verification/adg/run_benchmarks.py --case detonation --mode baseline \
  --det-final-time 0.00009 --fit-left 0.04 --fit-right 0.15 --resume
```

The current characteristic boundary is exercised but these benchmarks do not
isolate its reflection coefficient. A disagreement can arise from initialization,
kinetics, the 300 K variant, boundary interactions, or numerical error. A CJ-speed
match alone does not validate the reaction-zone structure or transport closure.

## Refinement with the existing solver

```bash
# Spatial self-convergence, both transport methods; full benchmark times.
python3 verification/adg/run_benchmarks.py --mode refinement --methods sipg,br2 \
  --auto-cells 64,128,256 --auto-degrees 1,2 \
  --det-cells 250,500,1000,2000 --det-degrees 2 --resume

# Time refinement at fixed meshes: divide both CFL and dt-max by 1,2,4.
python3 verification/adg/run_benchmarks.py --mode refinement --methods sipg,br2 \
  --auto-cells 128 --det-cells 1000 --time-factors 1,2,4 --resume

# Higher DG degrees use the existing generic limiter.
python3 verification/adg/run_benchmarks.py --case detonation --mode refinement \
  --det-cells 500,1000 --det-degrees 2,3,4 --resume
```

Those commands can take substantial time in this assembled serial solver.
The runner compares final profiles at identical physical positions and times;
it does not translate waves to hide phase/position differences. Output resolution
is shared within a case's sweep. For comparisons across separate sweeps, specify
the same `--profile-points`, e.g. `16000`, in both commands.
Successive RMS differences are reported for T, p, u, rho, H2 and HO2.
They must be inspected; no formal order is assumed for shock-limited solutions.
Step-count ratios identify time studies dominated by output events or other
step caps. Existing implicit tolerances are unchanged, so temporal refinement
can reach their error floor. These new self-convergence diagnostics do not
currently turn a nondecreasing sequence into an automatic exit-code failure.

## Outputs and statuses

Terminal progress defaults to every accepted step (`--progress-every 1`). Each
step prints a flushed `step_start` line before integration and a `progress` line
after acceptance, including physical time, accepted dt, cumulative retries,
step wall time and total wall time. Thus a slow first step is visible immediately.
History CSV/profile output retains its physical-time sampling interval.

Results go to `verification/results/adg/` by default. Each run has a descriptive
directory with a configuration/content hash and contains:

- `invocation.json`: actual command, settings, source/input/executable hashes,
  return code; written before launch so interrupted runs retain provenance.
- `config.txt`, `run.log`, `summary.txt`: chosen inputs, solver messages and
  completion/conservation outcome.
- `history.csv`: inventories, extrema, fronts, step counts, retry counts and
  wall time. Diagnostics are evaluated at output events, not every accepted step.
- `snapshots.csv`, `profile_0.csv` through `profile_4.csv`: initial state and
  quarter-time profiles on a uniform physical sampling grid. `profile_9999.csv`
  records the last usable state on failure and is excluded from final comparisons.
- `analysis.json` and PNG plots: numerical health, observables, paper errors,
  assumptions, and warnings.
- Detonation also has `current_model_reference.txt`; reference preparation
  writes CJ state text and detailed JSON under `initial_states/`.

`study_summary.json` collects all runs and refinement differences. It is the
latest aggregate report; individual run directories are retained. Failure of an
individual run is recorded and remaining runs continue; a preparation failure
blocks detonation cases but still permits autoignition cases.

Numerical health checks completion, finite/admissible states within the current
thermo range, species closure, and (for periodic autoignition) conserved total
mass, momentum, energy including formation energy, and H/O atom inventories.
Inventory totals use DG cell means. The default periodic tolerance is `1e-6`.
Momentum drift is normalized by initial total mass times the instantaneous
midpoint sound speed; the other drifts are relative to their initial inventories.
Open-domain detonation inventories can change through boundaries and are not
treated as conservation errors. Positivity/closure samples are diagnostics,
not a proof of positivity between sampling points.

Runner exit codes:

- **0**: numerical health passes; baseline/refinement cases also observe ignition
  or obtain a usable propagation fit. Smoke mode does not require those events.
- **1**: launch/preparation/numerical failure, missing requested saved run, or an
  explicitly requested scalar agreement gate fails.
- **2**: numerical health passes but a non-smoke run lacks ignition or sufficient
  reliable detonation propagation.

Paper agreement remains `NOT_ESTABLISHED_MODEL_VARIANT`. To apply your own
acceptance bounds to the detonation's scalar errors, explicitly select:

```bash
python3 verification/adg/run_benchmarks.py --case detonation --mode baseline --resume \
  --require-detonation-paper-bounds \
  --paper-speed-bound-percent 5 --paper-pressure-bound-percent 10 \
  --paper-temperature-bound-percent 10
```

These are user-selected bounds for a model variant, not tolerances stated by the
paper. The default runner reports differences without imposing those bounds.

`--resume` reuses completed runs only when configuration, source, input and
executable hashes match. Failed runs receive a new attempt directory.
Rebuild after changing code. To analyze saved profiles without launching either
the solver or the preparation helper:

```bash
python3 verification/adg/run_benchmarks.py --mode baseline --analyze-existing
python3 verification/adg/analyze.py /absolute/path/to/a/run_directory
```

The first command requires matching hashes and options, including the executable;
the second directly reads the specified run. `--no-plots` skips plotting.
