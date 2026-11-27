# Independent 1D reference suite

For the separate Aswin p=1 run on the current 1024-cell flame setup, with
comparison against saved PeleC and our p=0 results, see [ASWIN.md](ASWIN.md).

These drivers use the existing MPI 1D solver, with **HLLC and its LF fallback,
BR2, the exact full mass matrix, conservative reconstruction, direct Cantera,
and Aswin's nodal species correction**. No Ihme flux, pressure reconstruction,
energy relaxation or Ihme WENO is activated. Existing executables and defaults
remain available. The only new operator options are prescribed exterior states
and weak diffusive Dirichlet data at both ends, to match the reference cases.
The serial root solver is untouched.

Default integration is **LSERK2**, with an adaptive timestep: the minimum of
the advection, diffusion and chemistry estimates. The fast default chemistry
estimator is `cantera_bound`; see `../../docs/TimeIntegrators.md` for its
derivation and limitations. CFL defaults are 0.15, 0.5 and 0.5, respectively.
Every step recomputes the limits; timestep growth is capped at 1.25 and any
decrease takes effect immediately. `--dt-max` adds an optional cap.
`--integrator imex` selects our existing ARK3 with chemistry implicit. Explicit
chemistry stability does not restrict that mode. Failed adaptive steps roll
back the solution and halve dt, at most twelve times. Corrections remain
Aswin's existing policy, so accepted corrections are not themselves a
temporal error estimate. Refine dt to establish accuracy.

`--fixed-dt S` explicitly selects the old fixed-step behavior. It bypasses the
chemical estimator, checks fluid stability once, and never retries a failed
step. `--dt-mode fixed` without `--fixed-dt` selects the former case defaults;
the former 1 ns ignition setting is known to become unstable during ignition.

## Cases and comparison targets

| Case | Initial condition | Reference | Default DG run |
|---|---|---|---|
| ignition | H2:O2:N2 = 2:1:3.76, 1100 K, 101325 Pa, zero velocity | Adiabatic constant-volume Cantera IdealGasReactor, tight CVODE tolerances | 4 periodic cells, p=2, adaptive dt, 200 microseconds |
| flame | H2/air, phi=0.4, 350 K, 101325 Pa, 3 cm domain | **Time-evolved compressible PeleC**, two uniform resolutions | 256 cells, p=2, adaptive dt, 10 microseconds |
| detonation | H2:O2:N2 = 2:1:3.76, 350 K, 101325 Pa, complete overdriven ZND profile | SDToolbox ZND, D=1.15 DCJ (overdrive f=1.3225), shock-fixed frame | 400 cells, p=2, adaptive dt; short end time derived from reference length/speed |

All three use the exact pinned **LiDryer YAML from PelePhysics**, with N2 as the
dependent species. Cantera's chemistry, thermodynamics and transport handling
in our solver is unchanged. Formation energy is included in total energy.
These are numerical verification comparisons, not experimental validation.

For smooth ignition and flame cases WENO is off. For detonation the **original
compact subcell WENO** is on; this does not activate the newly added Ihme WENO.
The original limiter still needs the shock benchmark to establish its accuracy.

### Flame: precise adaptation and remaining model differences

- This is an explicitly adapted **planar PeleC PMF comparison**, not a verbatim
  reproduction of its perturbed, ten-step, AMR regression input.
- Pinned PeleC: `949e2bb67386bf4b16324b06555e303ff411e179`.
  Pinned PelePhysics: `6e8026fc6ed121c07e32c9d3fe1d1c919bafc64b`.
- The supplied upstream PMF file actually starts at **298 K**, despite its
  filename. This lies below several species' 300 K ranges enforced by our code.
  No coefficients or temperature bounds are changed. Instead, preparation
  generates a documented **350 K** Cantera FreeFlame profile and loads exactly
  that same data into both codes. FreeFlame is **initialization only**, never the
  compressible pressure/velocity reference.
- PeleC does not support 1D. Its PMF runs on a uniform **4 x 4 x Nz** grid, periodic
  transversely, with zero perturbation, no AMR, and identical conditions in
  every transverse plane. The extractor checks transverse variation.
- Both solvers prescribe the same fresh/products exterior states at the ends,
  including diffusive boundary data. This is **not an NSCBC/reflection test**.
- PeleC normally includes barodiffusion; our current transport does not.
  The isolated reference checkout receives one recorded patch removing
  `(X-Y)*grad(log p)` from its ideal-gas diffusion flux. No Soret, multicomponent
  diffusion, or barodiffusion is added to our solver.
- **Remaining known difference:** PelePhysics `Simple` uses generated transport
  polynomial fits, while ours queries Cantera directly. They are independent
  implementations of mixture-averaged transport and need not be bitwise equal.
  Residual disagreement after convergence cannot automatically be called DG
  error. The report retains this qualification rather than reporting a false
  accuracy PASS. Chemistry/thermo come from the same pinned mechanism.
- Default reference runs use Nz=1024, dt=1 ns, and Nz=2048, dt=0.5 ns. Their
  differences are reported. This joint refinement estimates sensitivity;
  additional separate spatial/time refinements may be needed. Matching cell
  counts is not a requirement for two methods of different order.
- Coordinates, density, velocity and pressure are converted explicitly between
  PeleC CGS and DG SI. PMF species columns are mole fractions; solver and output
  species columns are mass fractions.

### Detonation reference details

The front is at 3/4 of the domain, on a cell face. Fresh gas flows left at -D;
the burned reservoir flows left at -rho_fresh D/rho_burned. The reference is
stationary in these coordinates. Viscosity, heat conduction and diffusion are
off to match the ZND equations. Overdrive avoids the CJ sonic endpoint, but does
not assert linear stability; shock drift and profile changes are measured.

Preparation uses the SDToolbox already present under `aswin-dg-WENO`, without
editing it. A process-local adapter replaces its one-sided finite-difference
frozen sound speed with Cantera's exact ideal-gas sound speed, and tightens
post-shock tolerances to 1e-10. All imported SDToolbox file hashes are recorded.
Mass, momentum and stagnation-enthalpy flux consistency are checked before a
reference is accepted. A different installation can be selected with
`prepare.py --sdtoolbox /path/to/Python3`.

## WSL setup and full baseline runs

Run from the MPI folder. Use `python3`; do not install into the system Python.

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source '/mnt/e/DGFEM Combustion/.venv-adg/bin/activate'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1

python3 -m pip install -r verification/reference_suite/requirements.txt

cmake -S . -B build-cantera -DCMAKE_BUILD_TYPE=Release \
  -DCANTERA_ROOT="$PWD/verification/aswin/cantera-install"
cmake --build build-cantera --target reactive_reference_benchmark -j2

# Generates independent references and shared initial data, not DG trajectories.
python3 -u verification/reference_suite/prepare.py --case all

# One-time external build. Downloads PeleC and its pinned submodules.
# This can take substantially longer than compiling our small driver.
python3 -u verification/reference_suite/pelec.py build --jobs 2

# Check the external build and plot reader with exactly five reference steps.
python3 -u verification/reference_suite/pelec.py smoke --ranks 4

# Runs our three cases; the flame additionally runs both PeleC reference grids.
python3 -u verification/reference_suite/run.py \
  --case all --mode baseline --ranks 4 --integrator lserk2 --progress-every 100
```

PeleC requires Git, CMake >=3.23, MPI and a C++20 compiler. The build is isolated
under `verification/reference_suite/external`; it does not replace deal.II or
Cantera. The script only builds the `PeleC-PMF` target. `--directory` can put this
large checkout/build on the WSL Linux filesystem for faster compilation; then
pass its `build.json` using `run.py --pelec-build /path/build.json`.

Ignition and detonation can run **without installing PeleC or yt**:

```bash
python3 -u verification/reference_suite/run.py --case ignition --ranks 4
python3 -u verification/reference_suite/run.py --case detonation --ranks 4
```

Each invocation creates a new dated directory, freezes the references, saves
commands/binary hashes, and writes `REPORT.md`, `summary.json`, per-case logs,
`initial_uncorrected.csv`, `initial.csv`, `final.csv`, `history.csv` and plots.
`timesteps.csv` records the individual limits and estimator time at the
progress interval. `status.json` includes total estimator wall time, chemistry
estimator wall time, timestep range and retries. These costs are included in
the overall wall clock. `--chemistry-estimator cantera` enables the spectral
cross-check; `finite_difference` selects the old diagnostic estimator.
Failures are recorded and cause a nonzero exit status; they are not accuracy
passes. `--skip-pelec` explicitly makes a flame run **DG-only / reference pending**.

## Startup, convergence and smoke commands

### Degree-zero ignition/flame diagnostics

`run_p0.py` runs only homogeneous ignition and the premixed flame with one
constant conservative state per cell. It uses the same prepared baseline
profiles, Cantera backend, HLLC/LF fallback, exact mass (the scalar cell volume
at p=0), Aswin correction and LSERK2. WENO is off in these smooth cases.
The MPI and serial-root solver algorithms are not replaced.

```bash
cmake --build build-cantera --target reactive_reference_benchmark -j2

# Initialization only, both cases; zero timesteps.
python3 -u verification/reference_suite/run_p0.py --ranks 4 --initialize-only

# Full diagnostic runs: 4 ignition cells to 200 us, 256 flame cells to 10 us.
python3 -u verification/reference_suite/run_p0.py --ranks 4 --progress-every 100

# Assistant-sized smoke: exactly five accepted steps per case, actual baseline data.
python3 -u verification/reference_suite/run_p0.py --mode smoke --ranks 4 --progress-every 1
```

Use `--case ignition` or `--case flame` for a single case, and
`--ignition-cells` / `--flame-cells` to change meshes. Other `run.py` options
are forwarded, including `--integrator`, `--dt-max`, `--fixed-dt`,
`--initialize-only`, and `--final-time` (use a single case when overriding its
end time). The wrapper fixes `--degree 0`, `--br2-eta 2` and `--skip-pelec`.
It creates a new `p0_diagnostics_TIMESTAMP` directory with `p0_manifest.json`
and complete ordinary reference-suite results in each case subdirectory.
The flame report stays `PENDING_PELEC`; compare against the previously saved
PeleC profile at the same time. It does not rerun the expensive reference.

### Select the initial-data projection (all three reference cases)

Both `run.py` and `run_p0.py` accept `--projection l2` (the unchanged default)
or `--projection nodal`. This choice is independent of the full evolution
mass, HLLC/LF fallback, BR2, chemistry, time integration, and species correction.

- `l2`: the existing conservative L2 projection, integrated separately over
  each interval of the input table. It preserves conservative cell integrals
  up to quadrature accuracy; it need not preserve pointwise pressure.
- `nodal`: evaluate the input profile at the actual DG support points, use
  the existing Cantera conversion to form conservative states, and assign
  those states directly to the nodal coefficients. Degree zero uses a single
  midpoint. Higher degrees use GLL points. Boundary nodes use the trace from
  inside their own cell; a shock on a face retains distinct left/right data.
  This is interpolation, not conservative cell averaging. Pressure is
  reproduced at the nodes to EOS inversion accuracy, with no general guarantee
  between nodes or after time evolution. No constant-pressure assumption or
  energy reset is applied to the evolution.

For a flame-only p=0 run using the new projection:

```bash
python3 verification/reference_suite/run_p0.py \
  --case flame --mode baseline --ranks 4 --flame-cells 1024 \
  --projection nodal --integrator lserk2 --dt-mode adaptive \
  --final-time 1e-5 --cfl 0.15 --diffusion-cfl 0.5 --chemistry-cfl 0.5
```

Replace `nodal` with `l2` for the original projection; each invocation writes
a fresh result directory. For projection-only checks add `--initialize-only`.
For p>=1 use `run.py --degree P --cells N --projection nodal` with the usual
case options (`--skip-pelec` when reusing the saved reference).

`initial_uncorrected.csv` contains dense samples after projection and before
species correction. `projection_nodes.csv` records the DG support nodes at
that same stage. `initial.csv` records the state after species correction.
The report now separates `initial_projection_errors`, `projection_node_errors`,
`initial_after_correction_errors`, and `initial_correction_changes`. The nodal
error report compares T, p and velocity to the prescribed table; dense errors
can remain between nodes. Initial inventory differences between projection
choices are discretization differences, distinct from conservation during
evolution. Existing results are not rewritten.

For p=0, the existing BR2 volume and adjoint-gradient terms vanish. On a
uniform mesh its face flux reduces to

```text
G_hat = (eta/2) B_average (Z_right - Z_left) / h.
```

Consequently eta=2 recovers the physical two-point diffusive flux. The
prescribed boundary coefficient is then 2 B/h, corresponding to the half-cell
distance to the wall/exterior state. Using the higher-degree default eta=4
at p=0 would double this diffusion coefficient. This is a p=0 parameter
choice, not a change to Cantera viscosity, conductivity or species diffusion.
`run.py --degree 0` uses the same default; degrees 1 through 8 retain eta=4.
An explicit `--br2-eta` is available in `run.py` for documented diagnostics.

Degree zero removes within-cell polynomial variation, but can retain
cell-to-cell pressure errors because p(average U) need not equal average p.
Adaptive timesteps also change with degree; this default test is not a
controlled temporal-error comparison with the previous p=2 trajectory.
Use the same mesh and a common sufficiently small `--fixed-dt` for such a
comparison. Initialization-only output isolates projection from time stepping.
Smoke completion is not a uniformity/accuracy pass over the full ignition.

Short regression coverage includes degree-zero reactor-source consistency,
Cantera chemistry timestep estimates, the physical Fourier decay rate for
viscosity, periodic diffusion conservation and the prescribed boundary distance.

Before a long run, `--initialize-only` records projection/correction errors
without advancing time. It does not require PeleC.

```bash
python3 -u verification/reference_suite/run.py --case all --initialize-only --ranks 4

# Five steps each, actual prepared baseline initial conditions, no PeleC run.
python3 -u verification/reference_suite/run.py --case all --mode smoke \
  --data verification/reference_suite/data --ranks 4 --progress-every 1

# Higher spatial resolution and smaller timestep safety factors.
python3 -u verification/reference_suite/run.py --case all --mode refined --ranks 4 \
  --cfl .075 --diffusion-cfl .25 --chemistry-cfl .25

# Time-only refinement, useful for separating temporal from spatial error.
python3 -u verification/reference_suite/run.py --case flame --cells 256 \
  --fixed-dt 2.5e-10 --ranks 4

# Rebuild plots/reports without rerunning the solver.
python3 verification/reference_suite/analyze.py verification/results/reference_baseline_TIMESTAMP
```

`--cells`, `--degree`, `--fixed-dt`, `--final-time`, `--integrator`,
`--pelec-cells`, `--pelec-dt` and `--output` allow controlled experiments. Use
`--case` when overriding mesh/dt: one override otherwise applies to all cases.
Detonation cell counts must be divisible by four. Ignition references cover
200 microseconds. No reference is extrapolated to later time.

A standalone lightweight synthetic-flame smoke is also available:
`prepare.py --smoke --case all`, then `run.py --mode smoke`. Such data are marked
SMOKE ONLY and cannot be used for a baseline run. Smoke completion establishes
only that the drivers execute, not that combustion is validated.
Adaptive smoke mode stops after five accepted steps even if a chemical limit
makes the elapsed physical time smaller than the nominal smoke end time.
`status.json` records the actual time and labels the run `smoke_only`.

Completed handover checks and their limitations are recorded in `CHECKS.md`.
The fast non-simulation checks can be repeated with
`python3 verification/reference_suite/test_drivers.py`. MPI output equivalence
can be checked with `check_mpi.py RUN_WITH_ONE_RANK RUN_WITH_FOUR_RANKS`.

## Reading the results

- Ignition: compare the entire T/p/species histories, ignition delay, spatial
  uniformity and periodic mass/energy conservation; then halve dt.
- Flame: compare all fields against **PeleC at the same physical time** and
  inspect the difference between the two PeleC grids. Profiles are compared in
  absolute coordinates without shifting the flame to conceal propagation error.
- Detonation: compare steady profiles and front displacement. The two cells
  around the discontinuity are excluded from smooth-profile error norms; their
  location is documented, and the full unfiltered profiles remain plotted.
- Dense samples can reveal negative species between valid DG support nodes.
  Invalid primitive samples are counted; they are not silently clipped in the
  analysis. Initial shock-face traces are excluded only from the one-valued
  initial interpolation error, since the exact shock has two values there.
- Open-domain inventory changes for flame/detonation are **not conservation
  residuals**; a boundary-flux balance would also be required. Only periodic
  ignition has conservation drift computed directly.

References: [PeleC PMF](https://github.com/Pele-Suite/PeleC/tree/949e2bb67386bf4b16324b06555e303ff411e179/Exec/RegTests/PMF),
[PelePhysics LiDryer](https://github.com/Pele-Suite/PelePhysics/tree/6e8026fc6ed121c07e32c9d3fe1d1c919bafc64b/Mechanisms/LiDryer),
[Cantera reactors](https://cantera.org/stable/python/zerodim.html),
[SDToolbox](https://shepherd.caltech.edu/EDL/PublicResources/sdt/).
