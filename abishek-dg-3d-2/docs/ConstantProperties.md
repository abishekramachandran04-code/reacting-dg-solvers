# Constant-property nonreacting benchmark

The timings below record the implementation before packed transport optimization.
Current timings and gradient options are documented in `OptimizedTransport.md`.

`Physics/property model = constant` selects a calorically perfect gas with
constant viscosity and thermal conductivity. `cantera` remains the default.
The constant model requires `Physics/reacting = false`; attempting to enable
chemistry with it is rejected.

At startup Cantera evaluates the configured initial pressure, temperature and
composition once to calibrate R, cv, cp, viscosity and conductivity. The energy
offset is e_ref-cv*T_ref, preserving the reference conservative state. Evolution
then uses analytic formulas:

```
e(T) = energy_offset + cv*T
p = rho*R*T
gamma = cp/cv, cp = cv+R
c^2 = gamma*p/rho
Pr = viscosity*cp/conductivity
```

These coefficients do not change with temperature, density or composition.
No Cantera property calls are made by the constant model during primitive
conversion, flux evaluation, transport, timestep estimation or TGV diagnostics.
Cantera is still needed to load the mechanism and initialize the reference.
The existing temperature/admissibility bounds remain active.

The independent species are passive composition labels, with zero molecular
species diffusion and no composition dependence in the EOS or energy. This is
appropriate for the uniform-composition nonreacting TGV comparison. It is not a
frozen-coefficient approximation to a reacting or composition-dependent mixture.
The constant air model has six evolved fields versus stock FLEXI's five.

Full element matrices, BR2, LF/HLLC, SSPRK3 and its timestep/output controls are
unchanged. The transport tensor still includes all shear, dilatational and
viscous-work terms, plus conduction. Stored constitutive matrices and the
Newton/Jv machinery remain available.

## Reproduce the 8-cubed comparison

Run in WSL from the solver folder:

```bash
../.venv-adg/bin/python3 verification/tgv/compare_properties.py \
  --degree 1 --flux lf --ranks 4 --end-star 20 --repeats 2 \
  --output results/tgv_properties_new
```

This uses only an 8^3 mesh, runs each material model twice in reversed order,
and compares each run with the existing unmodified FLEXI build. It records
binary hashes, inputs, frozen coefficients, process wall times, sampled step
costs, conservation and kinetic-energy curves. Runs are sequential, with one
thread per MPI rank and identical output cadence in our two models.
`summary.json` contains medians and ratios; `comparison.png` shows the energy
curves and timings. Process timing includes MPI startup and output. These are
laptop timings, not a scalable solver performance study or DNS resolution test.

For just one model, use `verification/tgv/compare_flexi.py --properties constant`
with an empty output directory, or the normal TGV launcher:

```bash
../.venv-adg/bin/python3 verification/tgv/run.py --family low_mach \
  --cells 8 --degree 1 --flux lf --properties constant --ranks 4 \
  --end-star 20 --output results/tgv_constant_new
```

The reference values are the same gamma, viscosity and Pr used in the existing
FLEXI comparison; see `docs/ConsistentOperatorsWork.md` for pinned source
references and its BR2/exact-mass build configuration. FLEXI uses its stock
RK3-3 time integrator; ours uses SSPRK3. Their discretizations and output
implementation remain different even with matched constant gas coefficients.

## Executed validation

The core tests cover reference-state calibration, hot-state EOS inversion,
sound speed, constant heat capacity, isentropic pressure outlet, temperature
gradients, heat flux/stress work, diffusion timestep coefficients, and
independence from the mutable Cantera state. The CLI suite checks selection,
configuration metadata and rejection of reacting constant-property input.
Executed benchmark measurements are recorded in the accompanying validation
report and result directory.

## Measured results, 2026-11-13

`results/tgv_properties8/summary.json` records two sequential runs per material
model on 8^3 cells, p=1, LF, four MPI ranks, through t*=20. Median process wall
times, including MPI launch, initialization and output, were:

| Solver/material model | Median wall time | Steps |
|---|---:|---:|
| Our Cantera model | 117.255 s | 2938 |
| Our constant-property model | 75.222 s | 2938 |
| Unmodified FLEXI, constant properties | 9.720 s | 2800 |

Our two models each completed both trials with zero rejected steps. Constant
properties gave a 1.559x overall speedup (35.85% less wall time). Median sampled
step costs fell from 0.036608 s to 0.023183 s, a 1.579x speedup. FLEXI remains
about 7.74x faster than our constant-property model in this small test.

The largest difference between our material models' kinetic-energy histories
was 4.5529e-7, or 0.000496% of initial normalized kinetic energy. The constant
model's largest difference from FLEXI was 3.1260e-6, or 0.00340% of initial
energy. Final energies were 0.003910539384 (constant), 0.003910283934 (Cantera)
and 0.003911170122 (FLEXI). These errors include interpolation in time and
discretization differences; an 8^3 p=1 comparison does not establish DNS accuracy.

The frozen air coefficients were gamma=1.3959227046462375,
R=288.18653009108954 J/(kg K), cv=727.8858391023276 J/(kg K),
cp=1016.0723691934172 J/(kg K), viscosity=2.0906643119468944e-5 Pa s,
conductivity=0.029665380472581056 W/(m K), and Pr=0.7160758455774436.
Calibration was at 350 K and 101325 Pa with the existing air composition.
No 32^3 or 64^3 simulation was launched for this comparison.
