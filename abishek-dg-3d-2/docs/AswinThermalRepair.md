# Aswin species and thermal feasibility repair

The 2026-11-16 implementation retains conservative nodal initialization, exact full mass,
fluid overintegration, p+1 chemistry Gauss points and the original Aswin negative-species
nodal clip. It extends the subsequent species-only polynomial repair. Configuration records
`correction_implementation: species_thermal_feasibility_v2`. The previous executable,
library and correction header are preserved in `build/pre_aswin_repair_20261116`.

## Repair order

1. Reject nonfinite states or nonpositive density. Clip negative independent nodal species
   densities to zero. Dependent N2 remains `rho-sum(q_independent)`.
2. Allow negative dependent species and failed nodal EOS recovery to reach polynomial repair.
   Check fluid/chemistry/face/speed/support sets, the dense grid and Q2 directional extrema.
   Explicitly reject a post-clip species mean outside the accepted composition simplex.
3. Scale undershooting independent species toward `rho * mean_mass_fraction`. Apply a common
   species factor if needed to restore the dependent species, preserving post-clip means.
4. Intersect fixed-fluid thermal feasibility intervals for a further common composition
   scaling. Choose the largest feasible factor along that scaling. Recompute extrema and
   recheck the changed polynomial.
5. Perform final EOS validation. Reject an empty thermal interval or failed inversion with
   its point location and underlying EOS reason.

All five fluid coefficients remain bitwise unchanged. Scaling preserves species means
**after** nodal clipping. The initial clipping changes species and possibly elemental
inventories. No fluid contraction, temperature averaging, energy reconstruction, species
normalization or invented species floor is used by this repair.

## Temperature constraints

For partial densities q including the dependent species, define

```
rho_e = rhoE - |momentum|^2/(2 rho)
E_low(q)  = sum_k q_k e_k(T_min)
E_high(q) = sum_k q_k e_k(T_max)
```

The species energies include formation energy and use the same mechanism interval as Physics.
For a nonnegative mixture with positive heat capacity, `E_low <= rho_e <= E_high` bounds
temperature. At fixed fluid coefficients both bounds are linear in composition. Under
`q_k(theta) = rho * mean_Y_k + theta * (q_k - rho * mean_Y_k)`, each checked point supplies
an interval for theta. Intersect these intervals with [0,1], without assuming theta=0 is
thermodynamically feasible everywhere. An empty interval establishes infeasibility along
this scaling, not impossibility of every conceivable constrained composition redistribution.

Temperature can change when composition changes at fixed total energy. Preserving both
temperature and arbitrary corrected composition would generally require changing energy.
The implementation retains conservative energy and rejects infeasible repairs.

Nonnegative Q0/Q1 shape functions certify composition from nonnegative support values.
The lower thermal condition is convex in the conservative state. A stronger linear upper
certificate, `rhoE <= E_high` at every support node, also covers conversion of nodal velocity
variance into interior heat. With valid nodal EOS recovery, these certificates permit the
Q0/Q1 shortcut. Otherwise actual sampling and repair run. Higher-degree finite checks do
not constitute a positivity proof at every point of a multivariate polynomial.

## Diagnostics

Each rank saves `correction_failure_first_rankN.json` and updates
`correction_failure_latest_rankN.json` in the run directory. These contain global cell,
physical support coordinates, original/attempted coefficients, species names, mean weights
and per-node EOS reasons. SSPRK3 adds stage, time, dt and separate combined, chemistry and
transport RHS coefficients. These are the latest unscaled RHS values before the RK convex
combination, rather than a decomposition of the final accepted increment.

`correction_statistics.json` counts completed cell repairs from initialization and all
stage attempts, including attempts later rejected. It records clipping, dependent-species
repair, thermal repair, certified cells, factors and post-clip mean errors. The largest
normalized addition of independent species by clipping is also reported. These counters
are not accepted-step-only correction inventories.

## Verification

The positivity tests cover nodal clipping, interior undershoots, recoverable negative N2,
infeasible species means, species-only thermal repair, infeasible thermal means, interior
Q1 temperature overshoots, unchanged fluid coefficients, preserved post-clip species means,
batched evaluation equivalence and MPI failure snapshots with separate source terms.
The TGV rerun retains 8^3 p=1, Cantera/HLLC/BR2/SSPRK3, fluid Gauss 3^3 and chemistry Gauss 2^3.
