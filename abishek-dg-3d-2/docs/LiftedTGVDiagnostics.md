# Lifting-corrected TGV diagnostics

The original columns in `tgv_history.csv` remain the element-interior diagnostics.
New columns are appended; the time integrator, residual, BR2 penalty, mass,
quadrature, chemistry projection and species correction are not changed.

For each periodic cell K the diagnostic constructs a velocity-gradient correction
L_K from the central velocity trace u_hat=(u_minus+u_plus)/2:

```
(L_K, Phi)_K = integral_boundary_K (u_hat-u_minus) tensor n : Phi ds.
G_reconstructed = grad_h(u) + L_K.
```

The exact full element mass and stored face-lifting matrices solve these moments.
Gauss runs use their selected fluid face quadrature (six points per direction in
the requested p=3 run). The retained GLL path uses its full transverse face mass.
Owned and MPI-neighbor traces are treated identically, including periodic wrap
faces. This reconstruction currently requires a fully periodic Cartesian mesh.

Velocities on faces are obtained from the conservative traces, m/rho. The raw
volume gradient remains the conservative chain-rule gradient used by the existing
TGV diagnostic, regardless of the optional viscous operator gradient choice.
No BR2 eta multiplier is applied to the volume reconstruction: eta stabilizes the
numerical viscous face flux and is not a tuning parameter for measured enstrophy.

The curl is the antisymmetric part of G_reconstructed. Its squared magnitude is
integrated on the existing Gauss p+2 diagnostic grid. The following outputs allow
an explicit check of the diagnostic change:

- `enstrophy`: original, unweighted, element-interior vorticity norm / 2.
- `enstrophy_lifted`: unweighted reconstructed-vorticity norm / 2.
- `enstrophy_lifting_self`: squared lifting-vorticity norm / 2.
- `enstrophy_lifting_cross`: signed product of raw and lifting vorticity.
- `enstrophy_density_weighted` and `enstrophy_lifted_density_weighted`: the
  corresponding integrals weighted by rho. Their starred values divide by rho0
  as well as (U0/L0)^2, for comparison with density-weighted compressible conventions.

All unweighted starred quantities divide by (U0/L0)^2. The identity is

```
enstrophy_lifted = enstrophy + enstrophy_lifting_self + enstrophy_lifting_cross.
```

The cross term can have either sign. Reconstructed enstrophy is not necessarily
larger, and a smaller benchmark error is not guaranteed. There is no unique
universal "full enstrophy" for a discontinuous field without specifying a
gradient reconstruction. Keep both diagnostics rather than silently redefining
the old observable.

The same reconstructed velocity gradient is used for appended lifted strain
dissipation, pressure dilatation, solenoidal and dilatational proxies. These are
gradient-based diagnostics, not a contraction of the entire discrete DG RHS;
they do not by themselves close an exact discrete kinetic-energy budget.

## Validation and use

Manufactured checks cover exact full-mass weak moments, jump-only fields,
continuous periodic polynomials, density weighting, both GLL and Gauss rules,
and MPI partition faces. A Q1 sawtooth provides a deliberate negative cross term:
its central reconstructed gradient vanishes although its raw gradient is nonzero.
The tests also verify that evaluating the diagnostic does not change the residual.

The implementation is checked on tiny test geometries and bounded solver smokes,
each with at most 15 steps. The previous executable and source are saved under
`build/pre_lifted_diagnostics_20261115/`. No production-length run is launched
as part of the implementation checks.

`configuration.json` records diagnostic schema version 2 and the reconstruction.
The launcher copies this metadata into `tgv_setup.json`. The analyzer verifies
the decomposition and reports both peak values. Automatic plots show raw and
lifting-corrected enstrophy together and include separate contribution and
density-weighted plots. Older histories without the appended fields remain readable.

The previous completed run has only scalar histories, so its lifted history
cannot be reconstructed afterward. The new run must start from the initial state.

References: the [NASA Ames TGV report](https://www1.grc.nasa.gov/wp-content/uploads/C3.3_Ames.pdf)
uses lifted gradients for enstrophy and dissipation; the pinned
[FLEXI BR2 implementation](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/src/dg/lifting/lifting_br2.t90)
distinguishes volume-gradient lifting from its eta-scaled face contribution.
