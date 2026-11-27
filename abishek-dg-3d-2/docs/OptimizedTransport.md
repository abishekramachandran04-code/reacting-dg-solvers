# Shared transport workspace and selectable viscous gradients

Implemented in `abishek-dg-3d-2` on 2026-11-13. The preceding source, library,
executable and differential-test output are saved under
`build/pre_packed_transport_20261113/`. The original sibling solvers are untouched.

Independent fluid/chemistry Gauss overintegration was added subsequently;
see [Overintegration.md](Overintegration.md). The timings below describe the
original packed GLL path, not an overintegrated run.

## Runtime choices

The default remains the conservative-chain-rule method:

```text
subsection Numerics
  set viscous gradients = conservative_chain_rule
end
```

Select the primitive polynomial method with:

```text
subsection Numerics
  set viscous gradients = nodal_primitive
end
```

The executable can override that parameter directly:

```bash
build/reactive_euler_3d case.prm --viscous-gradients nodal_primitive
```

The TGV launcher and FLEXI comparison scripts expose `--gradients` with the
same two names. `configuration.json` records the actual choice, including a
command-line override, and `transport_storage = packed_reusable`.

Both choices evolve the same conservative state. Let Z=(u,v,w,T,X_independent)
and D be a stored directional differentiation matrix. Before BR2 face terms,
the default computes J_Z(U) D U; the alternative computes D I_p[Z(U)], where
the primitive nodal values define a tensor Qp interpolant. They generally
differ for nonlinear transformations. The primitive option retains our primal
BR2 penalty/adjoint form; it is not a wholesale replacement with FLEXI's DG code.

Both support reacting and nonreacting cases. To disable reactions while
retaining the same Cantera thermodynamics and mixture transport, use:

```text
subsection Physics
  set reacting = false
  set property model = cantera
end
```

This disables chemical production only. Heat conduction, formation enthalpy
transport, and corrected mixture-averaged species diffusion remain active.
`property model = constant` is a separate nonreacting material approximation,
documented in `ConstantProperties.md`; its passive labels have no molecular
species diffusion. Cantera remains the default material model.

## Optimizations implemented

- A persistent packed workspace holds owned nodal states/properties and normal
  viscous face fluxes. Cell-local flux and gradient buffers are reused; there
  are no floating-point hash keys or map-based flux caches in the transport RHS.
- Nodal conservative or primitive gradients are computed once per node per
  residual. Faces reference those data or receive their prepared traces.
- Known tensor-line indices permit exact reuse when conservative states are
  identical. This avoids repeated EOS inversion and preserves thin-slab
  cancellation. Reuse is confined to the current residual, with no approximate
  matching or stale data across stages/Newton probes.
- Contiguous component loops apply the stored directional derivative and face
  lifting rows. Full evolution mass, derivative, transverse face mass and
  lifting matrices are retained.
- Explicit fluxes use scalar stress/heat formulas and linear-cost corrected
  species-flux contractions. The constant-property path skips thermochemical
  gradient and species-flux work that has zero physical contribution.
- Explicit transport records contain no matrix objects. The nine constitutive
  matrices are allocated only when the existing matrix/implicit interface
  requests them. Preconditioning still assembles dense cell blocks; its gradient
  chain-rule probes no longer construct unused constitutive matrices.
- SSPRK3, LSERK2 and the explicit transport part of IMEX-C share one prepared
  advection/diffusion RHS. IMEX-CD retains its explicit/implicit split and uses
  the same optimized kernels independently.
- Advection/diffusion timestep estimation shares a primitive conversion and
  reusable coefficient buffers. Positivity checks and projected explicit
  chemistry source evaluation also reuse their working storage.
- Release compilation places `-O3` after imported dependency flags. No
  fast-math option or architecture-specific instruction requirement was added.

The workspace grows linearly with owned nodes and face points. Reusing stored
data trades some resident memory for much less allocation and repeated work.
It stores prepared traces for partition faces rather than preparing entire
neighbor cells. Per-cell flux/gradient scratch does not grow with mesh size.

## Communication and rejection handling

Mesh setup constructs a unique face list and neighbor packing plans. At each
RHS evaluation, nonblocking neighbor sends/receives exchange prepared traces;
local faces and physical boundaries are processed while messages are in flight.
Partition faces retain a single owner-computed normal flux. A second neighbor
exchange returns that flux to the other rank, preserving conservation and
avoiding duplicate Riemann solves. Preallocated buffers serve both phases.

If a local calculation fails with requests in flight, those requests are
completed before the exception is propagated collectively. The buffers can be
reused after a rejected stage. Legacy polynomial-halo helpers remain available
for existing interfaces, but the transport RHS uses the new face plans.

## Reacting and implicit framework retained

Initial conservative nodal interpolation, exact mass, Gauss p+1 full-mass
chemistry projection and quadrature-aware aswin correction are unchanged.
The gradient option changes viscous gradient construction only; it does not
change chemistry quadrature, projection, energy convention or source variables.

Newton-GMRES and directional Jv evaluate the selected residual with fresh
workspace data. The assembled preconditioner remains a frozen cell-mean
transport/chemistry approximation. At that frozen constant state the two
gradient definitions share the same linear chain rule. The existing local
chemistry Newton-LU and projected fallback remain available. SSPRK3 allocates
no implicit-stage workspace.

TGV diagnostics retain their established definition: physical velocity
gradients recovered from the conservative polynomial at diagnostic quadrature
points. This provides the same observable definition for both operator choices;
the stress diagnostic is not an exact accounting of the discrete viscous RHS.

## Verification and reproduction

`validation_report.json` records the completed build, tests, binary hashes and
run folders. Verification includes the manufactured distinction between the
two gradient definitions, full species/enthalpy flux comparisons, thin slabs
through p=3, reacting/nonreacting transport equivalence, Newton-GMRES/Jv,
cross-rank runs for all four methods, and comparisons against the saved solver
and parent 1D executable.

For the saved-solver comparison, initial states agree exactly and conservative
SSPRK3 updates agree to floating-point precision. A pressure-flux-scaled
roundoff allowance is used when opposite face contributions nearly cancel;
the raw residual differences are retained in the validation output.

Example WSL runs, using new output directories:

```bash
cd "/mnt/e/DGFEM Combustion/abishek-dg-3d-2"
../.venv-adg/bin/python3 verification/tgv/run.py --family low_mach \
  --cells 8 --degree 1 --flux lf --gradients conservative_chain_rule \
  --properties cantera --ranks 4 --end-star 20 --output results/tgv_cons_new

../.venv-adg/bin/python3 verification/tgv/run.py --family low_mach \
  --cells 8 --degree 1 --flux lf --gradients nodal_primitive \
  --properties cantera --ranks 4 --end-star 20 --output results/tgv_primitive_new
```

The executed performance comparisons use only an 8^3 mesh. Short reacting
smoke runs exercise the nine-species path; they are not a reacting DNS
validation. Full 32/64 benchmark campaigns remain separate.

## Executed 8-cubed results

All cases below use p=1, LF, four MPI ranks and SSPRK3 through t*=20. Each
completed 2938 steps with zero rejections. The retained conservative method
uses two trials per material model; the primitive option has one trial per
material model. Times include process startup and output.

| Material model | Before optimization | Optimized conservative, median | Nodal primitive, one trial |
|---|---:|---:|---:|
| Cantera | 117.26 s | 19.98 s (5.87x faster) | 19.59 s |
| Constant properties | 75.22 s | 9.74 s (7.72x faster) | 10.82 s |

The stock FLEXI median in the conservative comparison was 9.28 s, using
2800 steps. Our constant-property runtime is now close to it on this small
case. This does not establish performance at DNS scale or identical equations.
Per-step timings for the two gradient definitions are close here; startup
variation matters in a ten-second run. The large gain comes from the shared
implementation improvements while retaining the original gradient definition.

The warm fixed-state allocation check fell from 1,779,476 to 60 C++ allocations
per SSPRK3 step across four ranks, and from 164,039,008 to 3168 cumulatively
requested bytes. These are allocation counts/traffic, not peak resident memory.
The remaining warm allocations are small control/work-wrapper allocations.

Results, curves, actual inputs and hashes are under
`results/tgv_packed8_conservative/` and `results/tgv_packed8_primitive/`.

The source organization follows the persistent-array and staged communication
ideas inspected in stock FLEXI. References are linked in `FLEXIPerformance.md`,
which describes the historical pre-optimization implementation and measurements.
