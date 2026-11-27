# Time-integration optimization, 5 November 2026

This changes the 1D MPI implementation. All existing integrators, spatial
options, chemistry/thermodynamic/transport models, correction methods,
projection choices, RK coefficients and nonlinear/BDF tolerances remain.
Only short tests and five-step timing probes are run by the assistant.

## Source timestep estimation

With `V[q,a]=phi_a(x_q)` and `P=M^-1 V^T W`, the source Jacobian is
`J_DG=P diag(J_q) V`. Exact mass and p+1 Gauss points give `V P=I`.
Consequently its spectrum is exactly the union of the point spectra.
The implementation checks this identity for every cell at configuration
time and invalidates all associated workspaces when quadrature changes.

`cantera_bound` uses a positive weighted bound on `|J_q|` in this case,
instead of the more inflated `|P| |J_q| |V|` bound in support coordinates.
It retains the six-iteration maximum, positive scaling, safety factor and
Cantera constant-energy/dependent-species derivatives. Each intermediate
weighted row bound is valid, so tightening stops once it certifies the
required fluid step or remaining chemistry half-step. Every quadrature
point is still visited: no unsampled state or stale Jacobian is assumed.

This can permit a larger explicit chemistry timestep. It is a less
conservative valid rate bound, not just a faster computation of the old
number. Rate magnitude bounds do not prove nonlinear RK stability or
temporal accuracy; timestep refinement remains necessary.

`chemistry_estimator cantera_bound_dg` retains the previous DG-coordinate
bound and six iterations. `cantera` uses small point spectra when equivalent;
`finite_difference` retains the assembled DG spectral calculation as an
independent check. Other quadrature/mass combinations use the general DG
calculation. Optional pressure reconstruction also keeps that general path.

Arrays/matrices persist across estimates. Within one estimate, exactly
identical conservative point states reuse their Jacobian/bound/spectrum.
This cache is cleared at the next estimate. There is no tolerance-based
reuse across timesteps, and changing the state invalidates each cached entry.

## Implicit chemistry

Newton workspaces, basis tables and point buffers persist across stages.
Both the point solver and full projected fallback accept a previous-stage
source predictor only if it improves the residual. The original absolute
and relative convergence criteria remain. Exactly identical point IVPs
within a stage reuse their accepted result; no nearly equal states are merged.

When diffusion is absent, both public ARK split selections use this same
backend. They represent the same equations/tableau and now have identical
stage solves rather than comparing two different linear algebra engines.
The standalone global implicit-stage API remains available.

Chemistry residuals use the cached full-mass source projection, accumulate
in a small cell buffer and scatter once, rather than rebuilding a weighted
load and multiplying by the mass inverse on every RHS. Inactive chemistry
returns a zero source without cell quadrature work. Midpoint registers are
overwritten on the first stage instead of first zeroing an entire vector.

## Diffusion/coupled implicit stages

The scalar mass-inverted BR2/SIPG geometry is computed once. Thermodynamic
coefficients, alpha=gamma*dt and the cell-block preconditioner are updated
each macrostep as before. Analytic Cantera derivatives fill the independent
species part of the chemistry block; density/momentum/energy columns retain
the existing signed finite differences, with a full fallback if needed.
Species energies and small work vectors are reused within block construction.

The scaled state norm is constant during a Krylov solve and is reduced once
per Newton iteration. Accepted residual norms are retained rather than
reduced repeatedly. The original nonlinear residual, signed finite-difference
Jacobian action, right preconditioning, line search and tolerances remain.

## Strang and BDF

With WENO disabled and no stage prescription, the wrapper skips checks on an
unchanged state already corrected by the source or fluid integrator. Every
updated explicit chemistry stage and every BDF result still receives the
current correction. WENO and stage prescriptions retain their original calls.

BDF uses the same Cantera CVODE wrapper, conservative source, dense local
linear solver, tolerances and history restarts. Layout/projection arrays are
referenced rather than copied per point. Exactly identical point IVPs within
one half-step reuse a result. Calls across different half-steps do not reuse
ODE history or results. Accepted reactor and RHS-call counts remain available.

The expensive `solverStats()` map is optional:

```text
bdf_step_statistics 0  # production default
```

Use `--bdf-step-statistics` in the eight-scheme Python driver, or
`--bdf-step-statistics 1` in the C++ driver, to collect all internal CVODE
step counts. Otherwise `rank0_bdf_steps` is JSON null (CSV NaN) when BDF runs,
not a fabricated zero. Actual CVODE system/RHS counts and exact-cache hits
are still recorded. This flag does not change the ODE/tolerances.

## Verification and timing

Regressions check reacting temporal order, conservation, exact no-diffusion
ARK equivalence, source consistency with point and projected fallback paths,
cache invalidation, preserved stage prescriptions and BDF statistics on/off.
Rate bounds are checked against the independent assembled DG spectrum.

`verification/timestepping/benchmark_short.py` compares an archived original
executable and the optimized one on exactly five timesteps, with three short
repeats. It uses the existing ignition state, a saved referenced state near
the ignition temperature rise, and the p=3/512-cell premixed flame. Identical
small dt caps keep the physical times equal. Steady timing excludes step 1;
the final full-polynomial fields are compared as well as the saved timings.

These are implementation timing probes, not full physical benchmark runs or
evidence of universal speedups. The previous full-run results remain archived.

The recorded [outcome](../verification/results/time_optimization_20261105/OUTCOME.md)
and [complete matched comparison](../verification/results/time_optimization_20261105/COMPARISON.md)
include every method, including slower/noisy tiny-ignition measurements.
The flame chemistry-only IMEX integration cost fell from 24.104 to 13.252
ms/step; combined with timestep estimation this was a 1.70x short-probe
speedup. Other flame gains were approximately 1--10%. No full-run speedup
is claimed. Cantera Jacobian evaluation remains the dominant cost within
the explicit chemistry timestep estimator.
