# Independent fluid and chemistry overintegration

The 3D solver now retains its original GLL fluid path and adds independently
selectable Gauss rules for fluid and chemistry. Counts are **per direction**;
the conservative Qp coefficients, GLL support nodes, initial interpolation and
exact full evolution mass do not change. No fluid polynomial limiter or
cell-average temperature blending is introduced.

## Configuration

```text
subsection Numerics
  set fluid quadrature = gauss
  set fluid gauss points = 0
  set chemistry quadrature = gauss
  set chemistry gauss points = 0
end
```

Zero selects `2p+4` fluid Gauss points per direction, matching the 1D diagnostic
overintegration option. Zero selects `p+1` chemistry Gauss points, preserving
the latest campaign's chemistry default. Set positive counts independently
for quadrature-convergence studies; counts must lie between p+1 and 32.
`chemistry quadrature = gauss_p_plus_1` remains a compatible alias for Gauss;
an explicit chemistry point count determines the actual rule.

The executable also supports overrides, for example:

```bash
build/reactive_euler_3d case.prm --fluid-gauss-points 4 --chemistry-gauss-points 5
```

`--fluid-gauss-points` enables the Gauss fluid path. `--fluid-quadrature gauss`
selects automatic fluid points, and `--fluid-quadrature gll` restores the old
path. `--viscous-gradients conservative_chain_rule|nodal_primitive` remains
independent of quadrature. The ordinary executable/one-case launcher default
remains GLL fluid integration; the TGV sweep now defaults to Gauss integration.
Actual counts and the selected fluid operator are recorded in configuration.json.

## Fluid operator

Advection and BR2 diffusion are integrated at tensor-product Gauss points in
the volume **and on the faces**. In three dimensions, nonlinear face fluxes
need independent surface integration too. Precomputed full-mass matrices
apply the weak volume, face and BR2 adjoint terms. MPI neighbors exchange
prepared Gauss-point traces, with a single owner computing each normal flux.
Requests are completed before propagating a rejected residual.

At every integration point the solver reconstructs the conservative polynomial,
recovers the local Cantera thermodynamic state, and evaluates the full physical
flux. Formation energy, corrected mixture-averaged species diffusion and
enthalpy transport remain active. Both viscous-gradient options are supported:
the default differentiates conservative fields and applies the thermodynamic
chain rule; the alternative differentiates the primitive nodal interpolant.
Material coefficients and BR2 jumps still use the local conservative-state EOS.

Successive stored one-dimensional interpolation/derivative contractions preserve
constant extruded directions without amplified cancellation in a thin slab.
Reference-flux subtraction likewise protects free streams. Reusable cell
flux matrices and small point buffers avoid allocation at every quadrature
point. Full-volume quadrature properties are not cached across the entire mesh;
memory is owned polynomial/reference data plus partition-face traces and cell
scratch. No deal.II MatrixFree API is used.

The timestep estimator samples the active fluid volume points, Gauss faces and
support nodes. The assembled implicit block approximation and Newton-GMRES/Jv
remain available; Jv evaluates the selected residual.

## Chemistry operator and correction

The source projection is `S_h = M^-1 V^T W omega(U_h(x_q))`. Each point uses
its own recovered temperature/composition. Higher chemistry quadrature does
not replace temperature by its cell average. The selected rule is shared by
the explicit source, implicit chemistry and chemistry timestep estimator.
When the point count exceeds the polynomial dimension, the source remains
projected and is not incorrectly treated as independent point reactors.

The quadrature-aware Aswin policy is unchanged: nodal species clipping followed
by composition-only polynomial repair, preserving post-clip species means and
all density, momentum and total-energy coefficients. Its checks include the
selected fluid, chemistry and face points. Changing composition at fixed energy
can change recovered temperature; this is distinct from limiting fluid modes.
Thermodynamically inadmissible states are still rejected. Neither overintegration
nor finite-point checking is a proof of nonlinear stability or positivity
everywhere in the cell. Arrhenius rates are nonpolynomial, so no finite point
count is claimed to integrate them exactly.

## TGV launchers

```bash
cd "/mnt/e/DGFEM Combustion/abishek-dg-3d-2"
../.venv-adg/bin/python3 verification/tgv/run.py --family low_mach \
  --cells 8 --degree 2 --flux lf --properties cantera \
  --gradients conservative_chain_rule --fluid-quadrature gauss \
  --fluid-gauss-points 4 --end-star 20 --ranks 4 \
  --output results/tgv_gauss4_p2_new
```

An explicit four-point rule at p=2 is a selectable setting, not the automatic
eight-point rule. Use `--fluid-gauss-points 0` for the 1D-style automatic count.
Higher counts increase flux/Cantera evaluations; polynomial DOFs are unchanged.
The nonreacting TGV has no chemical source, so increasing chemistry points
does not stabilize its fluid evolution.

The nine-case sweep accepts `--fluid-quadrature`, `--fluid-gauss-points` and
`--chemistry-gauss-points` too. Use a **new output directory** after rebuilding
or changing quadrature: binary/settings checks intentionally reject mixing the
previous failed campaign with this implementation. Its first comparison plots
reuse the identical individual plots, and the terminal distinguishes solver
completion from plotting time.

## Executed verification

The 14-category C++ suite passed on 1, 2 and 4 MPI ranks. All 21 CLI checks and
48 cross-rank runs passed, including both gradient options, chemistry on/off,
and all four integrators. The retained GLL operator reproduced all 80 saved
initial/residual/update fields bit for bit. The 45 pinned parent-source hashes
are unchanged. Resume, plot-only and all six plot groups were checked too.

The nonreacting Cantera 8^3 p=2 LF/SSPRK3 regression, with four fluid Gauss
points per direction and default three-point chemistry quadrature, completed
t*=20 in 5100 steps with zero rejections. Its sampled temperature range over
the trajectory was 347.03--352.06 K; relative mass and total-energy drifts were
below 3.4e-13. The median interior accepted dt* was 0.003916. Sampled median
step cost was 0.200 seconds and recorded solver wall time was 1110 seconds;
some other verification ran concurrently, so this is not a controlled timing
benchmark. The original GLL run failed near t*=6.403.

This establishes a completed stability regression on that mesh, not DNS
accuracy or quadrature convergence. The automatic eight-point fluid rule at
p=2 and full p=3/16^3/32^3 campaigns were not run through t*=20. Detailed
evidence is in `verification/validation/overintegration_20261114.json` and
`results/tgv_overintegration_p2_gauss4/low_mach_lf_8_p2/`.
