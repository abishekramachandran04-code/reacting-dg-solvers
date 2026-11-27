# Chemistry quadrature and Aswin-style polynomial correction

These changes apply to the MPI 1D solver in `abishek-dg-code`; the serial
parent and the 3D solver are untouched.

The default chemistry volume rule is Gauss-Legendre with `p+1` points:
one for p=0, two for p=1, three for p=2 and four for p=3. This integrates
the degree-2p product of a linear source and a test function exactly.
Nonlinear Arrhenius chemistry is not polynomial; this is not a claim of
exact nonlinear integration or quadrature convergence for every case.
Explicit higher Gauss counts remain available for comparison.

Fluid quadrature, the DG support nodes, initial projection, full mass,
HLLC/LF fallback, BR2 and Cantera thermodynamics/transport are unchanged.
The chemistry RHS, implicit chemistry projection and chemistry timestep
estimator all use the same configured chemistry rule.

## Correction policies

`correction aswin` first performs the existing support-node clipping and
dependent-N2 closure. It then checks the represented polynomial at the actual
chemistry quadrature points, fluid quadrature points, faces, support points
and the existing additional interior check points. On an independent-species
or nitrogen-remainder undershoot, it applies composition-only polynomial
scaling toward the cell-mean composition. The scaling preserves degree and
species means after nodal clipping. The original clipping itself remains
nonconservative in individual species.

Density, momentum and total-energy coefficients are unchanged by this policy.
It does not use the old full-state thermodynamic contraction. If density or
thermodynamics cannot be made admissible by composition-only repair, it rejects
the state. Computed pressure and temperature can change when composition changes
at fixed energy. Correction inventories and pressure effects remain recorded
by the diagnostic driver.

The old literal node-only policy remains available as `correction aswin_nodal`
or diagnostic `--correction aswin_nodal`. Other correction policies are retained.
The new policy protects the checked points, not every real point in the cell,
and is not a WENO shock limiter or a resolution/accuracy guarantee.

## Configuration

Normal case-file options:

```text
correction aswin
chemistry_quadrature gauss
chemistry_gauss_points 0
```

Zero selects the automatic `p+1` count. `chemistry_quadrature gll` retains a
legacy GLL chemistry comparison. In diagnostic launchers, use
`--chemistry-quadrature gauss --chemistry-gauss-points 0 --correction aswin`.
Use a new output directory after rebuilding; an old campaign's binary hash
will not match for resume.

Re-run the coarse p=3 meshes with:

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
bash verification/diagnostics/run_flame_species_correction.sh full
```

This runs 256 and 512 cells sequentially on four ranks to 10 microseconds,
using nodal projection, LSERK2, adaptive CFL 0.15, four GLL fluid points,
four Gauss chemistry points, the full mass matrix and the updated correction.
`smoke` takes exactly five steps per mesh instead. Only the user runs the full
trajectories. Each completed full trajectory generates diagnostic CSVs and
two-curve PeleC/DG pressure and velocity PNGs.
