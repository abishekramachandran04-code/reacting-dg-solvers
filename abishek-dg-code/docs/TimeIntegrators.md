# Selectable time integration in the 1D MPI solver

The [5 November optimization update](TimeIntegratorOptimization.md) documents
the current point-coordinate rate estimator, retained `cantera_bound_dg`
option, reusable workspaces and optional BDF step statistics. With diffusion
absent, both ARK split selections now use the same local chemistry backend.

The MPI solver now supports the following eight requested combinations. These
add options; existing `imex`, `lserk2`, `lserk3`, `lserk4`, LF, SIPG, projection,
correction and mass choices remain available. The parent serial and 3D projects
are not changed by this extension.

| `time_integrator` | `implicit_split` | Fluid | Chemistry | Overall order |
|---|---|---|---|---:|
| `lserk2` | ignored | explicit midpoint | explicit, unsplit | 2 |
| `ssprk3` | ignored | SSPRK(3,3) | explicit, unsplit | 3 |
| `imex` / `imex_ark3` | `chemistry` | advection and diffusion explicit | ARK3 implicit | 3 |
| `imex` / `imex_ark3` | `coupled` | advection explicit, diffusion implicit | solved together with diffusion in each ARK3 stage | 3 |
| `strang_ssprk3_bdf` | ignored | SSPRK3, advection and diffusion explicit | adaptive implicit CVODE BDF | 2 |
| `strang_ssprk3_lserk2` | ignored | SSPRK3, advection and diffusion explicit | subcycled explicit midpoint | 2 |
| `strang_imex_bdf` | ignored | ARK3, advection explicit, diffusion implicit | adaptive implicit CVODE BDF | 2 |
| `strang_imex_lserk2` | ignored | ARK3, advection explicit, diffusion implicit | subcycled explicit midpoint | 2 |

Strang performs `C(dt/2) F(dt) C(dt/2)`. Chemistry is autonomous; fluid
boundary and forcing times are `t+c_i*dt`, not shifted by the first source
half-step. `implicit_split diffusion` is also available for a standalone
fluid-only ARK solve; it intentionally omits chemistry and is used internally
by the two Strang/ARK methods.

For the current baseline use:

```text
time_integrator strang_imex_bdf
projection nodal
correction aswin
mass_matrix exact
chemistry_quadrature gauss
chemistry_gauss_points 0  # p+1
flux hllc
viscous br2
cfl 0.15
```

The baseline fluid volume rule remains GLL. No NASA thermodynamics, Cantera
kinetics/transport, source, stress or heat/mass diffusion model is substituted.

## Macrosteps and chemistry substeps

* Unsplit LSERK/SSPRK: minimum of advection, diffusion and explicit chemistry
  estimates, with the existing safety factors.
* Chemistry-only IMEX: minimum of advection and diffusion.
* Coupled IMEX: advection estimate.
* Strang with SSPRK fluid: minimum of advection and diffusion.
* Strang with ARK fluid: advection estimate.

No explicit chemistry estimator is evaluated for an implicit chemistry or BDF
macrostep. Split explicit LSERK2 refreshes the existing Cantera chemistry
estimate inside each source substep, takes the minimum of that limit and the
remaining half-interval, and retries rejected local steps at half their size.
It uses the same DG source projection, positivity and full mass. Currently
these explicit source substeps synchronize their MPI minimum; they are not
independent per-cell clocks.

Stability estimates do not control splitting or temporal accuracy. The
comparison driver provides `--dt-max` and `--fixed-dt` for timestep refinement;
do not equate a stable large IMEX macrostep with a time-converged solution.

## Local BDF chemistry and exact source coordinates

At fixed density, momentum and total energy, evolve only the independent
species densities. The dependent species remains the existing last-species
closure; formation energy remains inside total energy. Every RHS uses
`Physics::chemistry`, including the existing smooth signed-probe convention
for implicit iterations. The accepted polynomial receives the current
correction after the source half-step.

Let `V[q,a]=phi_a(x_q)` and `P=M^-1 V^T W` (physical cell weights). The
semi-discrete source is `dU_nodes/dt=P omega(V U_nodes)`. With exact mass and
p+1 Gauss points, `M=V^T W V` and `V P=I`. Therefore the source ODE becomes
independent pointwise reactors in Gauss coordinates, without changing its DG
discretization. Both chemistry-only ARK Newton stages and BDF use this faster
path only after checking `V P=I`. Updates return to support coefficients as
`U_nodes += P (U_Gauss_new - U_Gauss_old)`. Density, momentum and energy
coefficients are never updated by chemistry.

Nonstandard quadrature/mass combinations retain the full projected cell ODE.
An overintegrated nonlinear source is consequently not replaced by nodal
reactors. Regression tests compare both paths to a small-step integration of
the same DG source.

BDF uses Cantera's CVODE wrapper with adaptive order 1--5 and dense local LU.
Local point systems (or a coupled cell system for noncollocated chemistry)
own their integration history. Exact conservative cell checkpoints permit
continuation across adjacent chemistry advances. Changes from transport,
correction or external edits restart the affected cell's systems. A changed
chemistry quadrature invalidates the stored layout, and rejection of a Strang
step invalidates its chemistry history before a retry.

For collocated chemistry, reconstruction uses a fixed cell anchor plus the
accumulated point-source change. This avoids repeatedly applying the
point-to-DG-to-point round trip during a valid continuation. RHS data are
owned by each local system, and no state-change threshold is used to accept
history reuse. Benchmark output reports BDF restarts, continuations and the
maximum last order reached during the step. Optional internal-step counters
report increments rather than recounting retained history. Settings (defaults shown):

```text
bdf_relative_tolerance 1e-10
bdf_absolute_tolerance 1e-15
bdf_max_steps 20000
bdf_max_order 5
chemistry_max_substeps 1000000
```

BDF species unknowns are scaled by a fixed cell density so the absolute
tolerance has mass-fraction units. These tolerances are internal source
error controls, not bounds on the full fluid/splitting error.

## Implicit stage setup

The E-drive step-67 `TimeIntegratorIMEXARK3.h` is the reference for the
equal-diagonal ARK3, reusable registers, frozen cell-block preconditioner,
right-preconditioned Newton--GMRES and line search organization.

The coupled method builds chemistry+diffusion blocks once per macrostep.
The diffusion-only fluid method builds diffusion blocks **after** the first
chemistry half-step; it does not differentiate chemistry or reuse a stale
coupled block. Cache matching includes the diagonal `alpha=gamma*dt` and
whether chemistry belongs to the implicit operator. A rejected macrostep
with a smaller dt rebuilds the correct blocks. All three implicit stages
reuse that macrostep's blocks.

A previous-stage source predictor is accepted as a Newton initial guess
only if its nonlinear residual improves on the known-state guess; otherwise
the known state is retained. Point chemistry Newton uses Cantera derivatives
with constant-energy/dependent-species feedback and retains signed finite
differences as a fallback. Neither optimization changes the ARK tableau or
the accepted-state correction policy.

## Run the two baseline comparisons

See [the driver instructions](../verification/timestepping/README.md). It has
five-macrostep smoke mode, all eight selectors, per-stage solver costs, separate
ignition/flame MPI counts, frozen references, resume support and PNG plots
from full within-cell reconstructions rather than only cell centres.

The older LSERK details follow for reference.

---

The serial solver in the root and MPI solver in `abishek-dg-code` accept:

```text
time_integrator imex       # default; existing four-stage ARK3
implicit_split chemistry # default; transport explicit, chemistry implicit
```

The original explicit integrator choices are `lserk2`, `lserk3`, and `lserk4`.
`implicit_split coupled` retains the previous IMEX transport-and-chemistry
implicit mode. The split setting applies only to IMEX; all physics is explicit
with LSERK. Existing case files retain their previous IMEX behavior. The
specialized verification executables continue to use their original integrators.

| Selector | Order | Stages | Coefficient source |
|---|---:|---:|---|
| imex | 3 | 4 | Existing ARK3(2)4L[2]SA tableau |
| lserk2 | 2 | 2 | Aswin `rk_coeffs()` / `rk_update()`, explicit midpoint |
| lserk3 | 3 | 3 | deal.II `LOW_STORAGE_RK_STAGE3_ORDER3`, Kennedy-Carpenter-Lewis 2000 |
| lserk4 | 4 | 5 | deal.II step-67 `LOW_STORAGE_RK_STAGE5_ORDER4`, Kennedy-Carpenter-Lewis 2000 |

RK3/RK4 call `TimeStepping::LowStorageRungeKutta::get_coefficients()` from the
installed deal.II version. RK4 uses the five-stage scheme selected by step-67.

## Stage updates

Let R(t,U) be the sum of the existing mass-inverted advection, transport and
Arrhenius residuals, with the selected exact/Lobatto evolution mass.
LSERK2 reproduces Aswin's recurrence, with q initially zero:

```text
q = a_i*q + dt*R(t+c_i*dt,U)
U = U + b_i*q
a = [0, -1/2], b = [1/2, 1], c = [0, 1/2]
```

This is explicit midpoint. Positivity, optional WENO and stage boundary
prescriptions follow each state update. The next RHS uses the corrected state.

RK3/RK4 use the 2R+ recurrence employed by step-67. Initially S=U_n and V=U_n:

```text
K = R(t+c_i*dt,V)
V_next = S + a_i*dt*K   # before changing S; omitted in the final stage
S = S + b_i*dt*K
```

The physical RHS stages V and final solution S receive corrections and boundary
prescriptions. Intermediate accumulated S values are not physical stage
solutions: RK4 has negative weights, so these accumulators must not be passed
to thermodynamics or positivity correction. The implementation keeps a fixed
number of vectors independent of stage count. Existing modular residual APIs
also require a shared combination scratch vector; this is not a claim of
strict two-vector storage for the complete application.

Characteristic ghost states are evaluated at each scheme's actual stage time.
The comparison driver's Aswin-style stage boundary prescription is reused.
There are no Newton, GMRES or implicit preconditioner calls in LSERK.

## Automatic explicit timestep estimate

Advection and transport retain the existing estimates, including degree,
selected mass, SIPG/BR2 penalty and a global MPI maximum. For LSERK the
chemistry estimate is computed from every owned cell's actual DG source block:

```text
J[(k,a),(l,b)] = sum_q P[a,q] * domega_k/d(rhoY_l)[q] * Phi[q,b]
P[a,q] = sum_d M_inverse[a,d] * h*w[q]*Phi[q,d]
```

The MPI 1D solver now defaults to `chemistry_estimator cantera_bound`. Cantera
supplies the concentration, temperature and pressure derivatives. The chain
rule holds rho, momentum and total energy fixed and eliminates the dependent
last species. For W in kg/kmol, e in J/kg and concentrations in kmol/m^3:

```text
dT/dY_l = -(e_l - e_last)/cv
dp/dY_l = (p/T)*dT/dY_l + rho*R_universal*T*(1/W_l - 1/W_last)
J_kl = (W_k/rho) * [rho*(dwdot_k/dC_l/W_l - dwdot_k/dC_last/W_last)
                    + dwdot_k/dT*dT/dY_l + dwdot_k/dp*dp/dY_l]
```

Here J is also d(omega_k)/d(rhoY_l), since rho is fixed. No chemistry source,
thermodynamic model, source quadrature or mass matrix is changed. Third-body
and falloff derivatives remain enabled in Cantera.

For the cheap default, form a nonnegative majorant implicitly:
`B = |P| |J_q| |Phi|`, with quadrature points summed as in the DG source.
For any positive vector w, `b = max_i (B*w)_i/w_i` bounds the spectral radius
of the actual DG chemistry Jacobian. Six positive scaling iterations tighten
this upper bound; every intermediate bound is valid, so convergence of a
power iteration is not assumed. Select `dt_chemistry = chemistry_cfl/b`.
This avoids the per-cell dense eigensolve and species perturbation loop.
It retains the full-mass/GLL high-mode amplification (2.5 for uniform p=2).
The estimate is refreshed on every step, without stale cross-step caching.

This is a conservative **rate magnitude** estimate, not a proof of RK
stability for arbitrary complex spectra or nonlinear, nonnormal chemistry.
In particular, explicit midpoint has no finite imaginary-axis stability
interval. Use the spectral option to investigate oscillatory mechanisms and
use timestep refinement to establish accuracy. Net production/depletion
alone is not used: it can vanish near equilibrium despite fast relaxation.

`chemistry_estimator cantera` uses the same Cantera derivatives but computes
the complete DG spectrum with LAPACK. `finite_difference` retains the old
species perturbation/spectral estimator as an independent diagnostic. For
these two spectral options:

For decaying modes, the selected RK stability polynomial determines the stable
step along each complex eigenvalue direction. For positive-real-part modes,
physical chemical growth is resolved with a cap of 1/abs(lambda). The minimum
is multiplied by `chemistry_cfl` (default 0.5) and reduced across MPI ranks.
Only modes smaller than 1e-9 of the fastest mode are discarded as negligible
conserved-element/null-mode differentiation noise. A nonreacting Physics
instance gives an infinite chemistry limit.

```text
dt = min(dt_advection, dt_diffusion, dt_chemistry)
```

`diffusion_cfl` and `chemistry_cfl` must be in (0,1]. These are frozen-state
stability/resolution estimates, not a proof of nonlinear stability or positivity.
Stages retain physical corrections and the existing rejected-step retry path.
IMEX does not compute or receive an explicit chemistry cap.

The MPI 1D IMEX paths also use a minimum over their explicit terms. Chemistry
implicit means no explicit chemistry limit; coupled diffusion/chemistry
implicit means only the advection limit. Taking the minimum of separate
limits is the requested policy, not a proof of stability of their summed
operator. Keep the safety factors and failed-step retries.

The serial root implementation is not changed by this update. The new options
and minimum policy described above apply to `abishek-dg-code`.

## Comparison commands in WSL

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source ../.venv-adg/bin/activate
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target reactive_aswin_comparison -j2

python3 verification/aswin/compare_integrators.py \
  --saved-case verification/results/premixed_exact_1024cells_10us_20261008_073616/premixed \
  --integrators imex_chemistry,lserk2,lserk3,lserk4 \
  --final-time 1e-6 --ranks 4 --cfl 0.15 \
  --diffusion-cfl 0.5 --chemistry-cfl 0.5 --max-steps 1000000
```

This runs all four LF/HLLC and SIPG/BR2 combinations with every selected time
integrator, from identical initial profiles, for identical physical duration.
Add `imex_coupled` to the comma-separated list to include the older global
implicit mode. `--schemes hllc_br2` selects only that combination. A fresh
timestamped folder contains per-step logs, limits, phase timers, initial/final
profiles, a source fingerprint, `comparison.json` and `timing.csv`.
The report includes species/pressure/temperature/velocity differences and
process/solver-step speedups against the matching chemistry-only IMEX run.

To also rerun Aswin with the same data preparation and mesh:

```bash
bash verification/aswin/run_all.sh --cases premixed --corrections aswin \
  --time-integrators imex,lserk2,lserk3,lserk4 --implicit-splits chemistry \
  --premixed-cells 1024 --degree 2 --premixed-time 1e-6 --mpi-ranks 4 \
  --cfl 0.15 --diffusion-cfl 0.5 --chemistry-cfl 0.5 \
  --output "verification/results/premixed_lserk_$(date +%Y%m%d_%H%M%S)"
```

The original `compare_splits.py` remains available for its original two-IMEX
comparison. Source files in `aswin-dg-code` are unchanged.

### Fixed-step comparison against Aswin

The comparison executable and `run_comparison.py` also accept `--fixed-dt S`.
With a positive value, all automatic timestep estimates are skipped, including
the initial estimate. The chemistry Jacobian and eigenvalues for timestep
selection are not computed. The final step is clipped to the final time; a
failed step terminates the run without reducing the fixed timestep. The default
value zero retains the previous automatic behavior. Normal `.prm` application
timestep selection is unchanged by this comparison-only option.

Pass `--time-integrators lserk2 --fixed-dt 1e-9 --aswin-dt 1e-9` to `run_all.sh`
for the requested matched RK2 speed comparison. For the complete 1024-cell,
four-rank, 1 us command, see `abishek-dg-code/verification/aswin/README.md`.
The chemistry-estimation timer is zero and matching fixed timesteps are checked
to give matching step counts. Each solver still uses its own spatial scheme
and selected mass matrix. IMEX remains available.

## Small verification gates

`reactive_lserk_tests` checks exact coefficient selection, complex chemical
stability radii, measured temporal orders with a time-dependent manufactured
forcing, full reacting midpoint RHS assembly, both evolution mass choices,
uniform reacting conservation, zero implicit solves, and bitwise agreement of
the selectable IMEX facade with both existing IMEX modes. Its MPI CTest variants
run with 1 and 4 ranks. `tests/run_mpi_smoke.py --time-integrator lserk4` checks
serial/MPI equivalence on tiny uneven partitions and physical boundaries.

These tests are small checks. Limiting/correction can reduce formal order when
active, and combustion accuracy still requires temporal refinement at the
chosen spatial resolution.

The implementation checks measured orders 1.99988, 2.99825 and 4.00160 for
RK2/RK3/RK4, respectively, in serial and on 1/4 MPI ranks. Tiny serial/MPI
profile checks differed by at most 9.2e-16 in scaled state values.

A 20 ns premixed probe (1024 cells, degree 2, 4 ranks, all four flux/viscous
combinations) completed all 16 runs without rejected steps. Relative to the
matching chemistry-only IMEX run, the largest pressure differences were
0.0079 Pa for RK2 and 0.000081 Pa for RK3/RK4. In this short probe LSERK solver
time was 1.02-1.15 times IMEX for RK2, 1.20-1.28 for RK3, and 1.49-1.62 for
RK4. The explicit chemistry timestep estimate consumed 40-57% of LSERK solver
time. These measurements establish neither a long-run speedup nor full flame
validation. The recorded data are in
`abishek-dg-code/verification/results/lserk_short_comparison_20261009/timing.csv`.

Sources: [deal.II step-67](https://dealii.org/current/doxygen/deal.II/step_67.html)
and the supplied `aswin-dg-code/dg-dealii-parallel/src/reacting-parallel.cc`.
