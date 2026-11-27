# Consistent full-mass operators and stock FLEXI comparison

This records the full-mass correction before the later packed-workspace optimization.
See `OptimizedTransport.md` for the current transport implementation, runtime
gradient options and performance measurements. The numerical mass/projection
configuration described here remains the default.

Implemented on 2026-11-13 in `abishek-dg-3d-2`. The original implementation is
preserved in `build/pre_consistent_operators_20261113`; the parent solver sources
are unchanged. `validation_report.json` records the executed checks and results.

## What changed and why

The old fluid residual combined the full three-dimensional inverse mass with
diagonal, underintegrated transverse GLL weights. At p=1 this amplified the
highest tensor mode by a factor of nine. Reducing a scalar CFL did not repair
that inconsistency. The new operator pairs the full mass with its derivative,
face mass and lifting matrices. GLL solution support and nodal flux evaluation
are retained.

For reference-cell mass M, directional derivative D and face interpolation E,
the stored lift is M^-1 E^T Mf, where Mf is the exactly integrated transverse
face mass. The matrices satisfy the full-mass summation-by-parts identity
M D + D^T M = E_plus^T Mf E_plus - E_minus^T Mf E_minus. Strong volume derivatives
and face flux corrections therefore use a consistent pair. The implementation
stores the full matrices and their exact tensor sparsity. Subtracting a
directional anchor flux preserves states constant along an extruded direction
before division by a small slab width.

The physical indices in the primal BR2 adjoint term were corrected: the
derivative in direction j uses B[j][d] for a face normal in direction d.
Discontinuous random velocity tests include transverse Stokes stresses and
check kinetic-energy dissipation. Positive BR2 eta values are now configurable;
the low-Mach TGV driver selects eta=2, supported by these tests. Other prepared
families retain eta=4. The numerical values of penalty/CFL controls are not
assumed interchangeable between codes.

The performance changes are:

- Reuse cached support evaluations and stored derivative/lifting rows.
- Share primitive conversion among the three advective flux directions and
  reuse left/right interface primitives.
- Reuse exact viscous states and gradients within each cell and residual call.
  Larger caches were benchmarked and were slower on this laptop. The optional
  `ADG_TRANSPORT_CACHE_POINTS` profiling override is bounded at 32768 entries
  plus one cell; the production default is per-cell reuse.
- Apply explicit constitutive tensor products by compact, exact contractions
  instead of allocating nine dense matrices at every point. Full constitutive
  matrices and assembled preconditioner blocks remain available to implicit
  methods. Tests compare every compact directional action with its matrix form.
- Remove unused full-cell residual containers and repeated explicit mass
  inversions. Compute diffusion timestep coefficients without constructing
  zero-gradient flux matrices.
- Sample wave speeds at the actual support nodes. For Q0/Q1 only, skip redundant
  interior density/species checks when nonnegative convex basis functions and
  admissible nodal states already certify those inequalities. The remaining
  thermodynamic checks and the chemistry correction remain active.

No deal.II MatrixFree framework was introduced. Newton-GMRES, directional Jv,
assembled block preconditioners, chemistry Newton-LU, and LSERK2/SSPRK3/IMEX-C/
IMEX-CD are retained. Nodal initial interpolation, exact evolution mass,
Gauss p+1 full-mass chemistry projection and the quadrature-aware aswin policy
remain the campaign configuration. No WENO was added.

## Timestepping and visibility

Fully explicit steps combine rates as
`dt_combined = 1 / (1/dt_advection + 1/dt_diffusion)`, followed by the chemistry
and user-cap restrictions. IMEX methods retain the restrictions appropriate to
their explicit split. Rejected steps retain the reduced cap, with at most 5%
growth per subsequent accepted step. Rejection reasons are logged.

`history.csv` now appends `dt_advection`, `dt_diffusion`, `dt_chemistry`,
`dt_combined`, `time_star`, `dt_star` and `wall_seconds`. Progress output is
flushed and shows the individual advection/diffusion limits. Dimensional time
is in seconds; `time_star=t*U0/L0`. For the low-Mach case one convective unit is
2.3649736427217015e-5 s, so t*=20 is 4.729947285443403e-4 s of simulated time.
An inactive or unevaluated timestep bound is `inf`; the output analyzer permits
positive infinity only in these four named bound columns and still rejects
nonfinite physical fields.

The TGV launcher defaults to t*=20. Low-Mach defaults are CFL=0.8, diffusion
CFL=0.5 and eta=2; the other families retain CFL=0.15 and eta=4. The convective
timestep cap is 0.01. Immutable prepared PRMs still contain the original
t*=0.1 startup settings; the launcher records its actual overrides in each run.

## Validation and measured results

See `validation_report.json` for binary hashes, completed runs, individual
timings, conservation and cross-code errors. The verification includes:

- Full-mass 3D SBP identities through p=3, high tensor-mode SSPRK3 stability,
  conservation, transport, chemistry, implicit Newton/Jv and thin-slab tests.
- The complete core suite on 1, 2 and 4 MPI ranks.
- A frozen uniform-state acoustic Fourier sweep at CFL=0.8 for p=1,2,3.
  This tests linear stability; it is not a nonlinear under-resolution guarantee.
- A 32^3 p=1 LF startup to t*=0.1, and short 8^3 p=2/3 LF/HLLC runs.
- All four methods compared across MPI ranks and against the parent 1D solver
  on short extruded advection/tracer cases.
- An 8^3 p=1 LF comparison with unmodified stock FLEXI through t*=20.

The final 32^3 p=1 LF run reached t*=0.1 in 62 accepted steps, zero rejections
and 167.14 seconds on four MPI ranks. Its ordinary step is approximately
3.8385e-8 s = 0.0016231 convective units. The separate limits are approximately
3.9942e-8 s advective and 9.8472e-7 s diffusive. This is about 5.1 times the
original 0.00031675 convective step. Kinetic energy decreased from 0.12261351
to 0.12254183; the maximum Mach number remained below 0.100.

The selected 8^3 p=1 LF cross-code run reached t*=20 with zero rejections in
our solver (2938 steps). Initial normalized kinetic energy agrees to roundoff.
Final values are 0.003910283934 (ours) and 0.003911170122 (FLEXI). The largest
absolute energy difference over the recorded history is 3.41678e-6, about
0.00372% of initial energy. Our run took 120.60 seconds; the FLEXI process
took 9.23 seconds (2800 steps, about 13 times faster overall). These are
single-run wall times, include different startup/output overheads, and use
the different material models described below. The remaining performance gap
is substantial and is not explained away by the close energy curves.

The before/after component benchmark uses the preserved old executable and
the current library, alternating three measurements each, on the same initial
32^3 p=1 case with four MPI ranks. It holds the original case controls fixed;
the production timestep comparison also includes the validated new CFL and
BR2 settings. Estimated SSPRK3 kernel cost is three advection/diffusion RHS
pairs plus four positivity calls. Full-run wall time additionally includes
timestep estimation, diagnostics, MPI and startup. Direct Cantera remains a
substantial cost; this is not a claim of performance parity with FLEXI's
constant-property gas model.

Median component timings in seconds (three alternating before/after samples):

| Component | Before | After | Speedup |
|---|---:|---:|---:|
| One positivity call | 0.19547 | 0.01418 | 13.8x |
| One advection RHS | 0.22703 | 0.11908 | 1.91x |
| One diffusion RHS | 0.85748 | 0.57239 | 1.50x |
| Timestep estimates | 0.42542 | 0.03798 | 11.2x |
| Estimated SSPRK3 kernel step | 4.03540 | 2.13113 | 1.89x |

The complete 32^3 run recorded a median sampled step cost of 2.64 seconds. Its startup
wall-time rate extrapolates to roughly 9.3 hours for t*=20 with LF alone; this
is a cost estimate, since timestep and flow complexity change later. LF/HLLC
are separate runs. The combination of about 5.1 times larger timesteps and
1.89 times faster kernels improves the estimated work per convective unit by
about 9.7 times before accounting for the old run's rejected steps.

The full 32^3 t*=20 run has not been executed. Coarse 8^3 agreement checks the
implementation against another code; it does not establish DNS resolution or
convergence of the Taylor-Green dissipation peak.

## Stock FLEXI setup and reproduction

The checked-out FLEXI source is clean at commit
`8983bcb13f3fe8337bbef1cde672bc18221f0a1b`. Its build uses Navier-Stokes, the
Taylor-Green testcase, BR2, GLL nodes, exact mass, standard DG, constant
viscosity, and no FV or split form. No upstream source was edited. The build
helper selects shared OpenMPI HDF5 libraries when available on Ubuntu because
the system static archives may not be position independent.

The comparison uses the upstream periodic 8^3 HOPR mesh, p=1, LF, Re=1600,
Mach=0.1, eta=2, reference gamma=1.3959227046462372 and Pr=0.7160758455774435.
Both use the uniform-temperature TGV initialization. FLEXI runs its existing
three-stage RK3-3; our solver uses SSPRK3. FLEXI has constant gamma/viscosity/Pr;
our solver keeps temperature-dependent Cantera thermodynamics and transport.
The comparison records these model and integrator differences explicitly.
Kinetic energy is density weighted in both outputs and compared after time
interpolation. It is a matched-reference comparison, not identical equations.

Run in WSL from this folder, with the existing verification Python environment:

```bash
../.venv-adg/bin/python3 verification/tgv/build_flexi.py --jobs 2
../.venv-adg/bin/python3 verification/tgv/compare_flexi.py \
  --degree 1 --flux lf --end-star 20 --ranks 4 \
  --output results/flexi_comparison_new

../.venv-adg/bin/python3 verification/tgv/run.py \
  --family low_mach --cells 32 --degree 1 --flux both --ranks 4 \
  --end-star 20 --output results/tgv_low32_updated
```

Use new output directories. `compare_flexi.py` also accepts p=2/3 and HLLC,
using the same fixed 8^3 mesh. A different mesh must be supplied through a
deliberate extension of that comparison workflow. Do not compare an 8^3
FLEXI result with a 32^3 result as an accuracy or runtime equivalence test.

## Source references and adopted ideas

SU2 was used for full-mass matrix organization, reuse of evaluated data and
combined convective/viscous rate estimation. Its inspected DG viscous method
is interior penalty, so it was not treated as a BR2 implementation.

- [SU2 DG Navier-Stokes timestep calculation](https://github.com/su2code/SU2/blob/6c0e5c5c720936b175c4004e57332884443437f5/SU2_CFD/src/solvers/CFEM_DG_NSSolver.cpp#L898)
- [SU2 inverse-mass application](https://github.com/su2code/SU2/blob/6c0e5c5c720936b175c4004e57332884443437f5/SU2_CFD/src/solvers/CFEM_DG_EulerSolver.cpp#L6799)
- [FLEXI matched derivative and lifting construction](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/src/dg/dg.f90#L174)
- [FLEXI exact-mass basis construction](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/src/interpolation/basis.f90#L718)
- [FLEXI BR2 lifting](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/src/dg/lifting/lifting_br2.t90)
- [FLEXI framework paper, Krais et al. (2021)](https://doi.org/10.1016/j.camwa.2020.05.004)

These algorithms were adapted to the existing matrix-based solver. The
source review alone was not used to justify a copied CFL value or a speedup.
