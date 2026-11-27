# Compressible and reacting TGV startup cases

The generated inputs `cases/tgv/compressible_hllc_8_p1.prm` and
`cases/tgv/reacting_hllc_8_p1.prm` use 8^3 periodic hexahedra, Q1, SSPRK3,
HLLC, BR2 eta=4, conservative chain-rule gradients, and direct Cantera
thermochemistry/transport. The reference Mach number is 0.5 and Re=1600.
The nonreacting case uses inert O2/N2 air; the reacting case uses the pinned
nine-species Li-Dryer mechanism and the existing periodic H2/air flame profile.
Both retain nodal conservative initialization and the exact full evolution mass.

Fluid volume integration uses 3^3 Gauss points per cell and face integration
uses 3^2 points per face. Chemistry uses p+1=2 points per direction, hence
2^3 points per cell, followed by the existing full-mass polynomial projection.
The quadrature-aware, species-only Aswin policy is retained.

The saved PRMs target t*=0.1 with adaptive timesteps, advection CFL=0.15,
diffusion/chemistry CFL=0.5, and dt_max*=0.001. They are prepared inputs;
the bounded checks below run copied inputs with shorter horizons. No C++
solver source or executable was changed for this setup.

## Bounded checks

From the solver root in WSL:

```bash
"/mnt/e/DGFEM Combustion/.venv-adg/bin/python3" verification/tgv/startup.py \
  --ranks 6 --mpi-bind-to core --output results/tgv_startup_new
```

`--prepare-only` regenerates the two inputs without running a solver.
`--families compressible` or `--families reacting` selects one family.
Use a new output directory. These case files are generated; copy an input
before making independent edits.

For each family the script first measures the actual transport and chemistry
timestep bounds with a three-step adaptive pilot. It then runs ten adaptive
steps using dt_max=min(0.001 tau, one quarter of the measured individual
stability bounds). Each invocation has a hard cap of at most 15 accepted
steps and disables rejected-step retries. The final horizon has a small
roundoff margin to avoid an extra, vanishingly small final step.
The test history records all stability bounds; no bound is bypassed with a
prescribed fixed timestep.

The script writes the exact input, binary/mechanism/profile hashes, reference
metadata, full raw/lifted diagnostics, conservation histories and analysis.
`startup_summary.json` records both families. Diagnostic and reference plots
are now generated automatically after each completed test, including a full
reference view and a simulated-window view. `--no-plots` skips them. See
[TGVReferencePlots.md](TGVReferencePlots.md) for sources, normalization and
model differences; these short windows do not establish benchmark accuracy.

Executed checks are saved in
`results/tgv_compressible_reacting_startup_20261116_final/`:

| Case | Accepted steps | Rejections | Final t* | Accepted dt* | Solver wall time |
|---|---:|---:|---:|---:|---:|
| Compressible nonreacting | 10 | 0 | 0.01 | 0.001 | 0.451 s |
| Compressible reacting | 10 | 0 | 0.00666762 | 0.000666762 | 1.114 s |

Each family also passed its three-step pilot. Relative mass and total-energy
drift stayed below 1e-14, implicit-work counters stayed zero, and all saved
temperatures and densities were admissible. The reacting source was active.
The initial reacting chemistry limit was dt_chem*=0.004679, compared with
dt_adv*=0.00265--0.00267 and dt_diff*=0.00535. This observation applies to
this short, coarsely resolved initial state, not to the later turbulent flame.

The first bounded attempt is retained separately. It exposed an extra final
step caused by floating-point summation; the test-horizon adjustment above
removed it without changing solver numerics.

## What p+1 chemistry integration means

Let V map the Qp coefficients to the tensor-product p+1 Gauss points and
P=M^-1 V^T W project the point sources back. With the exact element mass,
V P=I for this square Gauss grid (the implementation checks this identity).
Thus the chemistry-only semi-discrete equations can be represented as local
point ODEs on this grid. p+1 is the retained baseline for that formulation;
it does not imply a low-order or cell-average treatment of temperature.
The nodal species correction is a separate operation.

This spatial quadrature choice does not control ODE time accuracy or stiffness.
SSPRK3 still applies the chemistry timestep restriction. Nonlinear Arrhenius
sources are not polynomials, so p+1 does not make their continuous DG source
integrals exact. Chemistry quadrature/mesh refinement is needed before claiming
resolved reaction-rate or heat-release accuracy. The 8^3 Q1 configuration is
a startup check and underresolves the flame structure.

See [Cantera rate expressions](https://www.cantera.org/stable/reference/kinetics/rate-constants.html),
[Overintegration.md](Overintegration.md), and
[TGVBenchmarks.md](TGVBenchmarks.md) for the unchanged numerical formulation.

The physical setups retain the documented adaptations of
[Lusher & Sandham](https://doi.org/10.2514/1.J059672) for compressible TGV and
[Xu & Chen, Sec. II.2](https://arxiv.org/html/2302.07006v1) for the reacting slab.
Mach 0.5, 350 K, Li-Dryer chemistry and the viscosity-based length scale are
our choices, not an exact reproduction of a numbered reference DNS case.
