# Step-67 organization adapted to serial combustion

Reference implementation read from:
`C:/Users/Dell/OneDrive/Desktop/DG step-67 - Copy/compressible_euler`.
This change transfers the implicit solution method and storage organization
to the existing 1D serial combustion implementation. The code and new regression
tests have **not been compiled or executed** as part of this change. Performance
and numerical agreement must be measured on the user's WSL installation.

## Implementation mapping

| Reference step-67 implementation | Combustion implementation |
|---|---|
| `IMEXARK3Registers`, persistent vectors | `include/IMEXARK3.h`: persistent stages, explicit/implicit RHSs, known and final state |
| `IMEXStageJacobian::vmult`, directional finite differences | `source/ImplicitSolve.cc`: action of the component-scaled stage Jacobian |
| Newton with right-preconditioned restarted GMRES | Same Newton/GMRES organization, restart 30, up to 100 linear iterations, damped updates |
| Preconditioner frozen once per ARK step | One set of inverted cell matrices, reused across all three implicit stages |
| Local mass/diffusion blocks for fluid components | Full species/fluid cell blocks with point-local chemistry Jacobian and frozen transport chain rule |
| MatrixFree geometry/basis reuse | Cached scalar reference basis, gradients, face traces, mean weights and reusable cell RHS buffers in the serial FE operator |
| Iteration statistics | Newton/GMRES/Jv counts and component timings on every benchmark progress line |

The production implicit solver no longer assembles one global finite-difference
Jacobian column per unknown or factorizes a global sparse matrix at every Newton
iteration. A directional Jacobian action requires one full implicit residual
evaluation when its initial numerical probe is valid. Small point-local chemistry
Jacobians and full cell-block preconditioner matrices are still assembled.

The spatial implementation remains serial and uses the existing deal.II FE,
DoFHandler, and element mass matrices. It does not yet use deal.II's `MatrixFree`
framework, MPI, SIMD batching, or GPU kernels. The Jacobian action itself is
matrix free, as in the reference Newton solver. Thus it does not claim the
reference implementation's parallel throughput.

## Combustion-specific adaptations

For a stage, solve
`F(U) = U - U_known - alpha R_implicit(U) = 0`, where the complete implicit
residual contains chemistry and the selected SIPG/BR2 viscous and molecular
transport operator. With `s_i = max(1, abs(U_known_i))` and diagonal `S`, the
linear system is expressed in scaled conservative variables:

`J_scaled v = v - alpha S^-1 [R(U + epsilon S v) - R(U)] / epsilon`.

The probe is `epsilon = 1e-7 max(1, ||S^-1 U||_inf) / ||v||_inf`.
This avoids using the energy magnitude as a perturbation scale for every trace
species. Probe sign reversal and bounded shrinking handle invalid states.

For each cell, the frozen physical preconditioner is

`P_cell = I + alpha (C_cell tensor (M_cell^-1 K_cell))
            - alpha (J_chemistry_cell tensor I_basis)`.

Here `C = B d(u,T,X_independent)/dU`, including NASA formation energies in
`dT/dU`. `K` includes the volume gradient term, diagonal face penalty and
consistency terms, and the existing weak inlet transport boundary contribution.
It omits intercell off-diagonal blocks, which are handled by GMRES through the
complete residual. The chemistry Jacobian differentiates the species sources
with respect to density, momentum, total energy and independent species.
The preconditioner is inverted after component scaling and applied in the
current Newton scaling. It is an approximation to the Jacobian; the nonlinear
equations still use the complete state-dependent transport and reaction rates.

Clipping negative concentrations at zero would make a directional derivative
nonlinear in its direction. Internal Newton/probe evaluations therefore allow
the bounded signed-species continuation already indicated by the probe flag.
They also allow a `1e-4` relative temperature continuation of the adjacent NASA
polynomial and transport interpolation interval, so derivatives exist at the
300 K detonation initialization endpoint. Physical evaluations retain their
existing positivity and temperature-range checks. ARK stages are still
conservatively limited and their actual residuals recomputed afterward.

The ARK tableau, LF/HLLC fluxes, characteristic boundaries, SIPG/BR2 residual
formulas, WENO, quadrature orders and CFL formula retain their existing choices.
NASA polynomial evaluations use Horner form, species Gibbs energies are reused
within each rate evaluation, and transport-table logarithms and fixed Wilke
molecular-weight factors are prepared once when the table is loaded.

## Regression checks and WSL commands

`reactive_implicit_stage_tests` adds these checks:

- Cached values, gradients and means against independent deal.II FE evaluation
  for degrees 0–6, including endpoints, support points and quadrature points.
- Linearity of probe derivatives across zero species at 300 K; physical
  negative-species and out-of-range-temperature rejection.
- Implicit stages against a separately assembled dense Newton solver on small
  meshes: degrees 1, 2, 4; chemistry only, SIPG and BR2; periodic and weak inlet
  transport boundaries; hot reactive and more diffusion-dominated states.
- Direct evaluation of the physical stage residual and preconditioner reuse.
- Two ARK steps with persistent registers, one preconditioner build per step,
  and density, momentum and total-energy conservation for uniform reaction.

Build and run the regression suite yourself:

```bash
cd '/mnt/e/DGFEM Combustion'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

Then run both full paper-size benchmarks in a separate results directory:

```bash
source .venv-adg/bin/activate
python3 verification/adg/run_benchmarks.py --mode baseline \
  --progress-every 1 --results verification/results/adg_step67 --resume
```

Optional timing check at the **full autoignition spatial resolution**, with a
shortened final time (this is not full physical validation):

```bash
python3 verification/adg/run_benchmarks.py --case autoignition --mode baseline \
  --auto-final-time 1e-7 --progress-every 1 \
  --results verification/results/adg_step67_timing
```

Progress reports include `newton`, `gmres`, `jv`,
`implicit_solve_evaluations`, `preconditioner_builds`, `preconditioner_applications`,
`preconditioner_seconds`, `implicit_solve_seconds`, `implicit_rhs_seconds`,
`explicit_seconds`, and `limiter_seconds`. Implicit solve evaluation counts
cover Newton and Jacobian probes; the four accepted-stage RHS evaluations are
timed separately. Counts describe the successful attempt; step wall time also
includes any failed attempts/retries. Expected preconditioner builds are one
per successful ARK step. Compare median wall time over multiple representative
steps at matching mesh, degree, physical time, CFL and limiter settings; startup
and ignition chemistry can change the cost. No numerical speedup is claimed
before measurements are available.
