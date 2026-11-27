# Selectable conservative positivity correction

`Numerics/correction = aswin` remains the default. Its clipping and species-only
repair algorithm is unchanged. Select `ching` for the conservative alternative:

```text
subsection Numerics
  set correction = ching
end
```

The executable accepts `--correction ching` after the PRM filename. TGV `run.py`
and `sweep.py` accept the same option. Use a fresh output directory. Ching TGV
subdirectories have a `_ching` suffix.

## Reference and scope

The reference is Ching et al., *Positivity-preserving and entropy-bounded
discontinuous Galerkin method for the chemically reacting, compressible
Navier–Stokes equations*, [Section 4.3](https://arxiv.org/html/2310.17637).
We adapt its three positivity steps to our state and Cantera temperature range.
Our RK/IMEX stages and BR2 operator are retained. Entropy bounding, separated
convective/diffusive stages and adaptive viscous flux switching are not
implemented. The paper's full scheme and positivity theorem therefore do not
apply wholesale to this option.

## Algorithm and conservation

Our state is `[rho, rho*u, rho*v, rho*w, rho*E, q_0, ..., q_(Ns-2)]`, where
`q_i = rho*Y_i`; dependent N2 is `rho - sum(q_i)`. Formation energy remains in
the EOS. Every blend uses the **original pre-correction full-mass element mean**
with normalized mean weights. No nodal species clipping precedes this mean.

1. **Density:** scale rho and all partial densities about their original means
   with a common factor to impose `rho >= 1e-12 * mean(rho)` at checked points.
   Momentum and total energy stay fixed in this step.
2. **Species:** scale each of the Ns partial densities about its original mean
   using its own factor, including N2. Reconstruct rho from their sum. This is
   the paper's all-concentration operation translated to our rho plus Ns-1
   storage. Rho can change pointwise while its mean stays fixed. Recheck its
   density floor after the individual species changes.
3. **Thermodynamics:** if necessary, scale the entire conservative polynomial
   toward the original mean. The concave lower-temperature constraint is
   `rhoE - |rho*u|^2/(2*rho) - sum(q_i*e_i(Tmin)) >= 0`. We use the mechanism's
   Tmin instead of extrapolating NASA polynomials to zero kelvin. EOS-checked
   bisection also handles the upper temperature limit. The accepted factor is
   validated; it is not claimed to be the largest possible factor for that
   upper-temperature constraint.

All these operations preserve the original means of density, all momenta,
total energy and every species, including N2. Thus correction preserves elemental
inventories. Fluid polynomial variation can change, including temperature
variation when thermal limiting is needed. This can affect resolved reaction
rates; conservation does not make limiting physically invisible.

An inadmissible original mean is rejected: no conservative polynomial limiter
can repair that mean without changing it. Adaptive stepping retains the current
rejection/retry mechanism. There is no fallback to Aswin clipping. Fixed-step
runs fail on a rejected stage, as before. Newton/Jacobian probes retain their
signed extension.

## Checks and limits

The existing support, fluid, chemistry, face, speed and dense sampling sets are
checked, plus directional Q2 extrema. Extrema are recomputed after species/rho
changes. Final states must satisfy the ordinary Cantera EOS and existing `1e-12`
mass-fraction tolerance. A tiny negative mean within this tolerance is retained
rather than changed to make it positive. Larger negative means are rejected.
Finite checks do not prove positivity everywhere in a higher-order 3D polynomial.

Q0/Q1 may bypass sampling only when nodal states supply a convex certificate:
nonnegative partial densities, positive rho, the concave lower thermal bound,
and the stronger linear upper bound `rhoE <= sum(q_i*e_i(Tmax))`. This accounts
for possible interior heating from mixing velocities. Otherwise the complete
checked-point path is used.

`configuration.json` records the method and excluded paper features.
`correction_statistics.json` adds density/full-state activation counts, minimum
scaling factors and maximum pre-correction mean error. Counts include initial
and attempted stage corrections, including rejected attempts; they are not
counts of distinct physical cells. Aswin post-clip diagnostics retain their names.

## Validation and use

`tests/ChingPositivityTests.cc` checks identity on valid Q0–Q3 states, density,
independent/dependent species, zero-mean species, both temperature limits,
high-order undershoots, batched sampling, invalid mean rejection, and production
scatter of fluid changes. All conserved means are checked. CLI tests cover both
selectors and four integrators. Bounded TGV checks and a saved-binary Aswin
comparison are recorded in `verification/validation/ching_pathway_20261117.json`.
These are implementation checks, not completed reacting TGV validation.

The reacting profile smoke completed ten fixed steps of `1e-10 s` on 8-cubed Q1
cells with six ranks, fluid Gauss 3 and chemistry Gauss 2. Species limiting
activated, clipped-node count was zero, and H/O/N inventory drift was below
`8e-16` relative. Its maximum pre-correction mean error was `5.93e-16`.
The original Aswin initial/final CSV files matched the saved pre-change binary
byte for byte. Ching took 4.95 seconds versus 2.01 seconds for Aswin in this
short smoke; this is not a production timing or stability estimate. General
EOS validation costs more than Aswin's species-only certificate.

The full 16-category unit suite, Ching tests on one/six ranks, 27 CLI checks
(three-step caps) and six reference-plot tests passed. A three-step launcher
check generated the normal plots and reference overlays. No executable run
exceeded ten steps. To repeat the bounded conservation checks with a new output:

```bash
../.venv-adg/bin/python3 tests/run_ching_smokes.py --output build/ching_smokes_repeat
```

User-launched 8-cubed Q1 reacting comparison, fluid Gauss 3 and chemistry Gauss 2
per direction, retaining the last completed Aswin run's selected timestep cap:

```bash
cd "/mnt/e/DGFEM Combustion/abishek-dg-3d-2"
OUT="results/tgv8_p1_reacting_ching_$(date +%Y%m%d_%H%M%S)"
../.venv-adg/bin/python3 verification/tgv/run.py \
  --family reacting --cells 8 --degree 1 --ranks 6 --mpi-bind-to core \
  --properties cantera --gradients conservative_chain_rule \
  --correction ching --flux hllc --fluid-quadrature gauss \
  --fluid-gauss-points 3 --chemistry-gauss-points 2 \
  --cfl 0.15 --diffusion-cfl 0.5 --br2-eta 4 \
  --dt-max-star 0.1 --end-star 20 --output "$OUT"
```

Use `--correction aswin` with another output directory for the original path.
Completed runs retain automatic histories, plots and reference overlays.
