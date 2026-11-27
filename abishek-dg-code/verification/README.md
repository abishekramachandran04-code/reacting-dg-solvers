# Resolved flame verification

Run from WSL in the repository root:

```bash
cd "/mnt/e/DGFEM Combustion"
bash verification/run_all.sh full
```

The full script builds the executable, generates the Cantera freely propagating H2/air reference, and runs a sweep with polynomial degrees 3 and 4, 128/256/512/1024 uniform cells, and both SIPG and BR2. It writes individual logs and `verification/results/resolved_flame_metrics.csv`. To vary the sweep:

```bash
python3 verification/run_flame_resolved.py --degrees 2,3,4 --cells 128,256,512,1024 --rms-tolerance 10 --max-tolerance 50
```

The profile verifier uses the Cantera coordinates as quadrature breakpoints. Each reference interval is interpolated in **conservative variables**, and the projection integrates the polynomial basis against that interpolant on every interval. The comparison samples the DG polynomial and the reference at the **same position**, so it does not compare a cell mean with a point value. It reports:

- `T_rms_K`, `T_max_K`: spatial temperature error of the projected DG profile.
- `rho_rms_relative`, `u_rms_relative`, `Y_rms_max`: projection errors in density, velocity, and species.
- `conservative_mean_error`: change in the target conservative cell average, including any positivity rescaling.
- `positivity_adjustment_max_relative`: largest coefficient change made by the positivity safeguard after projection.
- `interior_T_rate_rms_K_per_s`, `interior_mass_rate_rms_per_s`, `interior_Y_rate_rms_max_per_s`: the semidiscrete reacting Navier–Stokes residual, excluding two cells at each boundary.

The sweep requires the temperature RMS projection error to decrease under mesh refinement. By default, the degree-4, finest-mesh RMS and pointwise errors must be below 10 K and 50 K; these are configurable *representation* tolerances, not flame-speed validation thresholds. The pointwise maximum includes Cantera knots and DG cell faces. The residual is reported without an automatic pass threshold because the solver's mixture transport approximation and open-boundary conditions are not identical to Cantera's free-flame model. The reference is also piecewise linear, so its derivative jumps can affect viscous residuals. A residual that stops decreasing needs investigation of those effects as well as the DG discretization.

To test an actual assembled IMEX stage from the high-order projected profile, pass a time step to the executable. This is intentionally separate from the sweep: the current finite-difference assembled Jacobian becomes expensive at high resolution.

```bash
./build/reactive_flame_resolved cases/h2o2.mech cases/h2o2.transport \
  verification/results/flame_reference.csv sipg 32 3 1e-12
./build/reactive_flame_resolved cases/h2o2.mech cases/h2o2.transport \
  verification/results/flame_reference.csv br2 32 3 1e-12
```

Increase `cells` and `degree` after those complete. The optional result prints `step_T_change_max_K`, the largest pointwise change from the **projected initial state** after one step. It does not compare an evolved transient with a steady Cantera flame. A propagation-speed validation requires time integration to a stable flame on a sufficiently resolved mesh with matched physical and boundary models.

## Evolved reacting flame

The evolved-flame test advances a compact slice of the H2/air flame with the
production IMEX ARK3 integrator. Advection uses LF or HLLC; chemistry and
viscosity, heat conduction, and molecular diffusion use the coupled assembled
implicit solve. It uses characteristic flow boundaries, inlet/outlet transport
conditions, and the degree-generic limiter. The reference profile is projected
with the same knot-aware conservative quadrature as the resolved profile test.

```bash
cmake --build build -j2
python3 verification/run_flame_evolved.py --mode smoke
python3 verification/run_flame_evolved.py --mode full
```

The smoke mode runs SIPG/HLLC at 16 and 32 cells and two time-step sizes. The
full mode runs SIPG and BR2 with LF and HLLC, using 16/32/64 cells for spatial
refinement and 32 cells with 4/8/16/32 steps for time refinement. The temporal
mesh is more resolved because the 16-cell projection causes irregular time
differences. It checks that the profile remains
physical, all three operator parts are active, temperature changes measurably,
the last spatial difference shrinks, and every successive time difference
shrinks. Each run writes a sampled
profile CSV and a log to `verification/results/`. The full test can take several
minutes because every implicit stage assembles a finite-difference Jacobian.
Use `--resume` to reuse matching completed cases after an interrupted run;
`--analyze-existing` only reapplies the checks to saved cases.

At the current revision, the default full study deliberately exits with a
temporal **FAIL** for SIPG/HLLC: on 32 cells, the temperature RMS differences
for 4→8, 8→16, and 16→32 steps are 0.00518, 0.02295, and 0.00258 K. All four
spatial sequences decrease, and the other three temporal sequences decrease.
Disabling WENO reduces but does not remove this time-sequence irregularity.
Thus the end-to-end temporal order of a limited reacting flame is not yet
established by this test.

The default front interval is 0.0205--0.0225 m and the final time is 2 ns.
This is an end-to-end evolution and self-convergence test, not a laminar flame
speed validation. The front position, initial/final mass and energy, and drift
from the Cantera profile are diagnostics. In an open domain, the integrated
mass and energy need not be constant. The Cantera transport model and the
solver's transport approximation differ, and the imported profile is only a
piecewise-linear interpolant. Change the interval, final time, meshes, and
time steps with `--left`, `--right`, `--final-time`, `--spatial-cells`,
`--spatial-steps`, and `--temporal-steps` for a more demanding study.
