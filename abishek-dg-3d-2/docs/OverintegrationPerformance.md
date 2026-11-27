# Batched overintegrated transport

The 2026-11-14 optimization retains conservative DG coefficients, exact full mass,
the selected Gauss volume and face rules, primal BR2, LF/HLLC, and the latest
quadrature-aware species correction. All operators use stored element matrices;
the deal.II MatrixFree framework is not used. Both viscous-gradient options and
the reacting/implicit interfaces remain available.

## Kernels

`ElementMatrices` stores small one-dimensional interpolation and derivative
matrices for each Cartesian sampling grid. A complete grid is evaluated by three
successive matrix contractions, reusing partial products across its points.
Anchored differences preserve exact cancellation in constant extruded directions.
The original point evaluator and full mass, projection, lifting and adjoint
matrices remain available as reference/general interfaces.

The correction workspace evaluates the existing sampling sets in batches. No
sample is removed: p=3 with six fluid Gauss points still checks 4,877 locations
per cell, including the 16-cubed dense grid. Reusable contiguous buffers replace
the per-point temporary states on the common no-repair path. If species repair
is required, the existing post-clip mean-preserving algorithm, dynamic Q2 extrema
checks and thermodynamic admissibility checks still run. No temperature averaging
or fluid contraction is introduced.

SSPRK3 remembers the final validated coefficients in its existing initial-state
register. It skips the next initial validation only after an exact comparison of
all owned coefficients. Caller edits, another trajectory, or a rejected stage
invalidate this reuse; intermediate and final stage checks remain active.

The fluid operator prepares complete volume and face grids. Prepared local face
records are reused rather than resampling endpoints. Normal lifting and the BR2
adjoint terms use full stored matrix products. Partition faces still have one
owner-computed conservative flux and use the two existing neighbor exchanges.

Adaptive CFL preparation batches the same volume, face and nodal samples. For
Cantera, its material records can be consumed by the first residual only when all
conservative coefficients and diffusion mode match exactly, and never for Newton
probes. The cache is consumed once; it cannot cross changed RK stages. Constant
properties use their inexpensive analytic formulas instead of retaining this
mesh-sized material cache. Constant-property gradient mapping bypasses unused
composition conversions.

TGV diagnostics share the grid interpolation kernels and reuse primitive-state
storage. Conservation inventories, wave/diffusion maxima and diagnostic reductions
are grouped by MPI reduction operation. Their mathematical definitions are retained.

## Runtime controls

The TGV launcher accepts `--mpi-bind-to auto|core|hwthread|none`, defaulting to `auto`.
Auto binds ranks to cores when they fit the physical core count exposed by Linux;
otherwise it leaves placement to the scheduler. This WSL instance exposes six
cores/twelve hardware threads, so eight ranks use the latter policy. Explicit
hardware-thread binding is also available and records its actual launch options.
It keeps one OpenMP/BLAS/deal.II thread per rank. Explicit binding avoids forced
oversubscription; `none` retains the preceding unbound launch behavior. Binding
and four-versus-eight-rank scaling should be measured on the available WSL CPU
topology rather than assumed to double performance.

`--history-every N` selects the full TGV diagnostic interval (default 10).
`--progress-every N` independently controls progress/status output. Changing
either interval does not change the integration, correction or CFL policy.
Completed `run.py` cases now generate their diagnostic plots automatically;
`--no-plots` skips that postprocessing. Existing histories can be plotted with
`verification/tgv/analyze.py RUN_FOLDER --plots-dir RUN_FOLDER/plots`.

A full run command for the requested 64-cubed scalar DOF case is:

```bash
cd "/mnt/e/DGFEM Combustion/abishek-dg-3d-2"
../.venv-adg/bin/python3 verification/tgv/run.py --family low_mach \
  --cells 16 --degree 3 --properties constant --gradients conservative_chain_rule \
  --flux lf --fluid-quadrature gauss --fluid-gauss-points 6 \
  --ranks 8 --mpi-bind-to auto --end-star 20 --cfl .8 --diffusion-cfl .5 \
  --br2-eta 2 --dt-max-star .01 --history-every 20 --progress-every 100 \
  --output results/tgv16_p3_constant_optimized
```

This command is supplied for later use; the implementation checks do not launch
this full campaign. Constant properties are an explicitly selected nonreacting
model; reacting runs continue to require Cantera. Their reference energy offset,
Mach and Reynolds scaling are retained.

Optional host-specific build tuning is available with
`-DADG_NATIVE_OPTIMIZATION=ON` and `-DADG_ENABLE_IPO=ON`. Both default to OFF;
ordinary Release builds already place `-O3` last for the solver kernels. Native
builds require a compatible CPU. No fast-math option is introduced.

## Bounded verification

Measured ten-step initial-state smokes (p=3, six Gauss points per direction,
conservative gradients, LF, SSPRK3; portable Release build):

| Mesh / material / placement | Before: median step | After: median step |
|---|---:|---:|
| 16-cubed, constant, 8 unbound ranks | 4.466 s | 1.168 s |
| 4-cubed, Cantera, 4 unbound ranks | 0.1204 s | 0.0320 s |

The matched 16-cubed case improves by 3.82x per step. The complete final nodal
state comparison on the 4-cubed Cantera case has maximum scaled difference
1.07e-12 across all conservative and derived fields (density/energy differences
below 1.2e-15 on the same scale). All runs complete ten steps without rejection.

Additional target-mesh smokes measured 1.14 s/step on eight automatically placed
ranks versus 1.36 s/step on four core-bound ranks. With adaptive preparation and
the same dt cap, ten-step solver wall times were 12.83 s for constant properties
and 19.30 s for Cantera. These are individual short measurements, not statistical
scaling estimates. Eight ranks share the six physical cores exposed by WSL.

All 14 core test categories pass on one rank. The overintegration regression
also passes on four and eight ranks, including stored-matrix polynomial
reproduction, correction equivalence, exact thin-slab cancellation, periodic
conservation, cache invalidation, both gradient choices, reacting projected
chemistry, and the existing implicit Newton/Jv solves. Unit-test trajectories
use at most four DG time steps. No production-length simulation is performed.

`verification/performance/transport_smoke.py` limits each executable invocation
to at most 15 time steps, normally ten. It records the input, binary hash, actual
step count, history and warm median step time. `--adaptive` exercises the CFL
preparation at the same timestep cap. `--fields` saves the complete final nodal
state for comparison against the frozen pre-optimization executable.

The pre-optimization executable, library and source are preserved under
`build/pre_speedup_20261114/`. The associated small comparisons are stored under
`build/speedup_smokes/`; validation results are recorded in
`verification/validation/overintegration_speedup_20261114.json`.

These smokes establish short-trajectory equivalence and initial-state execution
cost. They do not establish turbulent-phase cost, long-run stability or DNS
accuracy, and no full TGV campaign is run as part of this change.
