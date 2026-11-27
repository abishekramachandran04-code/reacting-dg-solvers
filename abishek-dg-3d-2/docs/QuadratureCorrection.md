# Projection and species correction

The conservative state is `[rho,rhou,rhov,rhow,rhoE,rhoY_0,...,rhoY_(Ns-2)]`. The final species is
`rho - sum(rhoY_independent)`. Total energy includes formation energy and all three kinetic terms.

Initial data are evaluated at the FE_DGQ GLL support points and stored directly. There is no initial
L2 projection. For discontinuous supplied data, support points on cell boundaries take the inward
trace using `nextafter`, as in the parent. At degree zero the support point is the cell midpoint.

On the unit cube, the full mass matrix is integrated with Gauss p+3 (at least two) points per
direction. Its inverse is cached. A physical element's mass is `volume * M_ref`. No mass lumping is
available. Chemistry uses p+1 Gauss points per direction by default (higher counts are selectable) and

`P = M_ref^-1 V^T W`, `R_chem = P omega(V U)`.

The affine physical volume cancels from P. This is a DG polynomial-space source projection; it
does not clip detached quadrature samples. Before using point-coordinate chemistry Newton solves
or the corresponding timestep bound, the code checks every entry of V*P against identity with
tolerance 2e-11. A full projected element chemistry solve and majorant bound remain available if
that algebraic check fails.

The default correction retains the campaign `aswin` nodal clip, with the 2026-11-16
species/thermal feasibility extension described in [AswinThermalRepair.md](AswinThermalRepair.md):

1. Clip negative independent nodal species densities to zero. Leave the five fluid coefficients
   unchanged. Recompute dependent-species closure and allow composition/EOS failures to
   reach polynomial repair; invalid density and nonfinite states are rejected.
2. Check the actual fluid/chemistry/face/speed/support sampling sets and a tensor dense check grid.
3. If composition fails inside the cell, compute the **post-clipping** mean. Scale each failing
   independent species polynomial toward its mean mass fraction times rho. Apply a common
   composition blend if needed to restore the dependent species.
4. Preserve every post-clip species mean and all fluid coefficients during that interior repair.
   Intersect fixed-fluid thermal feasibility intervals for further common species scaling
   when needed. Reject if this composition-only repair cannot restore admissibility.

Q2 repair additionally checks directional polynomial extrema along tensor support/Gauss lines.
This extends the parent's 1D quadratic-extremum check. In multiple dimensions, these remain finite
checks, not a proof of positivity at every point of a multivariate polynomial. The ordinary
accepted-state Cantera tolerance is 1e-12 in mass fraction. No historical correction selectors,
energy bubbles, pressure reconstruction or nodal-only `aswin_nodal` branch are exposed.

Correction is applied to physical RK stage states and known stage vectors. Newton/Jacobian probes
use the parent's smooth signed composition extension, without clipping a derivative direction.

The selectable `Numerics/correction = ching` pathway performs conservative
density/species/full-state scaling about the original pre-correction means.
It includes dependent N2, permits fluid variation to change, and performs no
nodal clipping. See [ChingPositivity.md](ChingPositivity.md) for the reference,
temperature-range adaptation, checks and limitations. Stages and BR2 are retained.

CSV initial profiles follow the campaign convention: interpolate T, p and velocity linearly,
interpolate composition in mole coordinates, return mass fractions and recover EOS-consistent
density. Supported headers are `x,rho,u,T,p,species...` and
`x,rho,u,v,w,T,p,species...`; units are SI and species columns are mass fractions in mechanism order.
The supplied density is checked for consistency at each row. Profiles are extruded in y and z.
