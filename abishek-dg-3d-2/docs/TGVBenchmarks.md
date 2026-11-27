# SSPRK3 Taylor-Green benchmark setup

Eight ready-to-run parameter files live in `cases/tgv/`: low-Mach LF and HLLC, compressible
nonreacting HLLC, and compressible reacting HLLC, each on 32^3 and 64^3 hexahedral cells.
All use Q1 initially, SSPRK3, the full exact mass, the existing GLL/Gauss rules and latest aswin
correction. Newton/Krylov and local implicit chemistry stages are not invoked or allocated by these runs.
Other solver integrators remain available for unrelated cases.

Two additional 8^3 Q1 inputs retain fluid Gauss overintegration (three points
per direction) and p+1 Gauss chemistry integration. They cover compressible
nonreacting and reacting HLLC/SSPRK3 flow with Cantera. See
[CompressibleReactingTGVStartup.md](CompressibleReactingTGVStartup.md) for
their bounded startup runner, executed results, and chemistry-quadrature meaning.

## Chosen parameters

| Family | Reference Mach | Reference Re | Composition/thermal field | Flux |
|---|---:|---:|---|---|
| `low_mach` | 0.1 | 1600 | Inert O2/N2 air, initially uniform temperature | LF and HLLC |
| `compressible` | 0.5 | 1600 | Same inert-air model and temperature convention | HLLC |
| `reacting` | 0.5 | 1600 | Li-Dryer H2/air equilibrium flame slab | HLLC |

The cold/reference state is 350 K and 101325 Pa. Air mass fractions are O2=0.233, N2=0.767.
For each family, the generator reads the actual Cantera reference density, sound speed and viscosity:

`U0 = M0*c0`, `L0 = Re0*mu0/(rho0*U0)`, `tau = L0/U0`.

The periodic cube is `[0,2*pi*L0]^3`. Thus Re uses L0, not the cube side. Nonreacting runs use a
two-species inert mechanism extracted without changing the O2/N2 thermo or transport data from
the pinned mechanism. Reacting runs retain the pinned nine-species Li-Dryer YAML.
The exact dimensional scales, measured reference gamma/Pr and all input hashes are in
`verification/tgv/manifest.json`.
Use matching Python/C++ Cantera versions for preparation and execution; their versions and the
generated input hashes should accompany comparisons.

The prepared PRMs end at **t*=t*U0/L0=0.1**, a laptop startup window. The updated `run.py`
defaults to **t*=20**; specify `--end-star 0.1` for startup validation. The startup window does not reach the classic
late-time turbulent-dissipation peak. For a longer nonreacting comparison, set `--end-star 20`.
Extending the reacting case is a separate explicit-chemistry cost decision. No 32^3 or 64^3 run is
automatically launched by preparation, builds or CTest.

Q1 has eight scalar DOFs/cell: 32^3 cells have 64^3 scalar DOFs, and 64^3 cells have 128^3 scalar
DOFs. Discontinuous DOF counts are not an assertion of equivalence to a finite-difference grid or
of DNS resolution. The inert and reacting conservative states have six and thirteen components,
respectively. `run.py --dry-run` reports DOFs and a coefficient-storage lower bound; face caches,
containers, MPI, output and external-library overhead add memory.

## Initial fields

With X=x/L0, Y=y/L0, Z=z/L0:

```
u =  U0 sin(X) cos(Y) cos(Z)
v = -U0 cos(X) sin(Y) cos(Z)
w = 0
p = p0 + rho0 U0^2/16 (cos(2X)+cos(2Y)) (cos(2Z)+2)
```

For the nonreacting cases T=T0 and density follows the ideal-mixture EOS at the perturbed pressure.
The `uniform_density` alternative is supported explicitly but is not selected in these files.

For the reacting variant, the generator constructs a smooth fuel/air mixing slab along x, applies
Cantera HP equilibrium, and stores both its temperature and equilibrium mass fractions in
`verification/tgv/data/reacting_profile.csv`. The table is mirrored for exact periodic endpoint
composition/temperature and slab symmetry. At runtime the TGV velocity and pressure are applied
to the interpolated thermal/composition profile and density is recovered from the EOS. Conservative
states are then interpolated nodally into the DG space, as in the existing solver.
Equilibrium is prepared at p0; applying the spatial pressure perturbation and DG interpolation can
give the resulting 3D state a finite initial chemical source.

This setup uses a full HP-equilibrium flame state; it should be described as the documented
reacting variant rather than assigning it a numbered case from the source paper. The prepared
profile spans about 350–1985 K. No heat-release source is added to total energy: formation energy
is already included; reported heat release is a diagnostic.

## References and adaptations

1. **Hillewaert & Carton de Wiart, _DNS of the Taylor-Green vortex at Re=1600_.**
   [Workshop problem definition](https://how5.cenaero.be/sites/how5.cenaero.be/files/BS1_TaylorGreenVortexRe1600_0.pdf).
   Basis for the periodic fields, low-Mach choice and Reynolds number. The workshop specifies
   constant-gamma/reference-Pr conditions; these cases retain Cantera's variable properties.
2. **Lusher & Sandham (2021), _Assessment of Low-Dissipative Shock-Capturing Schemes for the
   Compressible Taylor-Green Vortex_, AIAA Journal 59, 533–545.**
   [DOI: 10.2514/1.J059672](https://doi.org/10.2514/1.J059672).
   Basis for a compressible TGV comparison. Mach 0.5 is our initial subsonic choice; this is not
   a claim to reproduce the paper's supersonic results or its numerical scheme.
3. **Xu & Chen (2023), Sec. II.2.**
   [Reacting hydrogen TGV configuration](https://arxiv.org/html/2302.07006v1).
   Source of the slab construction: fuel Y(H2)=0.0556, oxidizer Y(O2)=0.233, R=box-side/8,
   tanh stiffness 3, and constant-pressure/enthalpy equilibrium. Our changes are the Li-Dryer
   mechanism, cold temperature 350 K, Mach 0.5, and a length selected from actual Cantera
   viscosity. The paper uses Boivin chemistry and a 300 K cold state. These adaptations change
   the physical comparison, so its DNS curves are contextual references, not exact error targets.

350 K leaves margin above the common 300 K lower limit of the pinned thermo data. The generator
does not extrapolate NASA polynomials or relax the existing thermodynamic checks. At this state,
the measured inert-air reference gamma is about 1.3959 and Pr about 0.7161; neither is overwritten
to force a constant-gas reference match. `references.json` records the sources in machine-readable form.

## Running

Run from `abishek-dg-3d-2` using the Python environment containing Cantera and NumPy:

```bash
# Inspect the 32^3 low-Mach pair without launching it:
python3 verification/tgv/run.py --family low_mach --cells 32 --dry-run

# Run the 32^3 LF/HLLC pair with identical p/CFL/end-time settings:
python3 verification/tgv/run.py --family low_mach --cells 32 --ranks 4 --output results/tgv_low32

# Other two families:
python3 verification/tgv/run.py --family compressible --cells 32 --ranks 4 --output results/tgv_comp32
python3 verification/tgv/run.py --family reacting --cells 32 --ranks 4 --output results/tgv_react32
```

### Conservative Cantera mesh/degree sweep

The new overintegration path is described in [Overintegration.md](Overintegration.md).
The executable and one-case launcher retain their original GLL default; the
sweep now defaults to Gauss fluid integration with automatic 2p+4 points per
direction. Independent `--fluid-gauss-points` and `--chemistry-gauss-points`
options are available. Use a new output directory with the rebuilt executable.
The failure below records the preceding GLL campaign.

**Observed limitation (2026-11-14):** the 8^3 p=2 LF case at the defaults below
failed near t*=6.4033, after the 8^3 p=1 case completed t*=20 in 19.16 solver
seconds with zero rejections. A diagnostic reproduced a nodal temperature below
the pinned 300 K thermo limit; interior diagnostic quadrature had reported a
minimum near 325 K. Halving CFL from a saved state near t*=5.9 still encountered
the boundary near t*=6.402. That is a late-state control, not a fresh low-CFL
validation. Nonlinear aliasing is a leading suspect: this advection operator has
no dealiasing or split-form stabilization. FLEXI's own
[TGV tutorial](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/docs/documentation/04_tutorials/05_tgv/index.md)
demonstrates an unstabilized crash and describes those remedies. A numerical
remedy had not yet been validated in that investigation. The remaining campaign cases were not
started. `--resume` retries the same numerical method; it does not repair this
failure. Evidence is in `verification/validation/tgv_failure_20261114.json`.

`sweep.py` runs the nine combinations of 8^3, 16^3 and 32^3 cells with p=1,2,3
sequentially. It fixes the material model to Cantera, reactions off, conservative
chain-rule viscous gradients and SSPRK3. Defaults are low-Mach M0=0.1, Re=1600,
LF, Gauss fluid quadrature, four MPI ranks, CFL=0.8, diffusion CFL=0.5,
BR2 eta=2 and final t*=20. Chemistry defaults to p+1 Gauss points independently.
This is the compressible solver's low-Mach approximation to incompressible TGV.
These are element counts; each element contains (p+1)^3 scalar coefficients.

```bash
cd "/mnt/e/DGFEM Combustion/abishek-dg-3d-2"
../.venv-adg/bin/python3 -u verification/tgv/sweep.py \
  --cells 8 16 32 --degrees 1 2 3 --ranks 4 --flux lf --end-star 20 \
  --fluid-quadrature gauss --fluid-gauss-points 0 \
  --output results/tgv_cantera_conservative_gauss_sweep
```

Append `--dry-run` to inspect all nine configurations without execution. The
largest case has 2,097,152 scalar DG coefficients and 12,582,912 conservative
coefficients. Runs are sequential to avoid retaining several cases in memory.
Snapshots remain disabled; all scalar diagnostics and plots are enabled.

Plots update after each completed case. Each run has its own `plots/` directory,
and the sweep's `plots/` directory overlays the completed mesh/degree cases:

- `kinetic_energy.png` and `enstrophy.png`: nondimensional volume means.
- `dissipation.png`: kinetic decay, direct stress dissipation, solenoidal and
  dilatational proxies, pressure dilatation and the kinetic-energy budget residual.
- `thermodynamics.png`: temperature bounds, maximum Mach, minimum density and
  mean heat release (zero for these nonreacting cases).
- `timestepping.png`: accepted, advection and diffusion timesteps in convective
  units, sampled step cost, elapsed wall time and cumulative rejected steps.
- `conservation.png`: mass, total energy, momentum and independent-species drift.

`summary.csv`, `summary.json` and `sweep.json` record results, progress and binary
provenance. `tgv_rates.csv`, `tgv_analysis.json`, `history.csv` and
`tgv_history.csv` remain available in each solver output folder. Each attempt's
`launcher.log` records the wrapper, while its nested solver `run.log` reports
live step progress. The terminal prints that log's path when starting a case.

Repeat the identical command with `--resume` to skip completed cases and retry
incomplete cases in a new attempt folder; old output is retained. Repeat it
with `--plot-only` to regenerate plots from completed cases without launching
any simulations. The settings and executable hash must match the original
sweep. Use `--cells 8 --degrees 1` to select a smaller sweep in a new directory.
On a solver failure, the launcher reports its physical/convective stop time,
status error, last rejected-step reason and log paths instead of exposing only
the outer Python subprocess traceback. Incomplete output is retained.

Change `--cells 32` to `--cells 64` for the refinement. To exercise the workflow cheaply, append
`--smoke`: this uses only 8^3 cells and three fixed 1e-13 s steps, regardless of the nominal grid.
The wrapper rejects nonempty run directories. It never modifies a prepared PRM file. Alternatively,
run a selected PRM directly with `mpirun -np 4 build/reactive_euler_3d cases/tgv/<name>.prm`.

LF here means **local Lax-Friedrichs/Rusanov**, with `a=max(|u_n,L|+cL,|u_n,R|+cR)`.
Both fluxes retain acoustic dissipation; their relative behavior is measured, not assumed.
Adaptive stepping uses the same CFLs but can select different subsequent dt as the fields evolve.
`--fixed-dt <seconds>` sets exactly matched fixed timesteps and bypasses the adaptive stability
estimates. The reacting adaptive runs retain the existing chemistry and diffusion restrictions.

History-only output is the default. `--snapshots` enables VTU/PVTU, and `--csv-snapshots` also enables
the gathered nodal CSV files. This avoids allocating/gathering a large output field solely for
startup diagnostics. `Output/history every steps` defaults to 10 here and always includes initial
and final states; snapshots/progress use `Output/every steps`.

## Diagnostics

`tgv_history.csv` contains density-weighted kinetic energy, enstrophy, direct stress dissipation,
solenoidal/dilatational diagnostics, pressure dilatation, mean heat release, temperature bounds and
maximum Mach. Nondimensional scales are rho0*U0^2, U0^2/L0^2 and rho0*U0^3/L0.
Diagnostics use tensor Gauss p+2 quadrature and physical velocity gradients.
The original columns use element-interior gradients. New schema-2 histories append
central-trace lifting-corrected enstrophy and related diagnostics, with raw, squared
lifting and signed cross contributions retained separately. See
[LiftedTGVDiagnostics.md](LiftedTGVDiagnostics.md).
Here kinetic energy is `<rho |u|^2/2>` and enstrophy is the unweighted volume mean
`<|curl u|^2/2>`. The direct stress diagnostic is `<tau:grad u>`; its definition remains valid
for the variable-density reacting case.

```bash
python3 verification/tgv/analyze.py results/tgv_low32/low_mach_lf_32_p1 \
  results/tgv_low32/low_mach_hllc_32_p1 --plot results/tgv_low32/comparison.png
```

`run.py` now automatically generates an overview and kinetic-energy, enstrophy,
dissipation, thermodynamic, timestep and conservation figures after each completed
case. They are saved in the case's `plots/` directory and the campaign's `plots/`
directory. Use `--no-plots` to disable automatic plotting.
Supported reference curves are overlaid automatically. A separate
`reference_comparison.png` shows the full reference and the simulated window;
sources, hashes and model differences are in `reference_comparison.json`.
See [TGVReferencePlots.md](TGVReferencePlots.md) for the three family-specific
datasets and their normalization. Reacting comparisons are literature context
because our physical setup differs from the paper.
For an already completed run, `analyze.py RUN_FOLDER --plots-dir RUN_FOLDER/plots`
creates the complete figure set from the histories without launching the solver.

The analyzer writes `tgv_rates.csv` and `tgv_analysis.json`, including the finite-difference
kinetic-energy decay rate and budget residual `pressure_dilatation - viscous_dissipation - dK/dt`.
That residual also contains time/quadrature/differentiation errors; it is not a pure flux-dissipation
measurement. For variable viscosity, do not identify volume-averaged direct stress dissipation
with the sum of solenoidal/dilatational proxies without the required additional terms.
Very short smoke windows are unsuitable for accurate differentiated decay curves.

The general `history.csv` tracks conserved inventories and implicit-work counters, which remain
zero for these SSPRK3 cases. `status.json` distinguishes completion from early termination.
The wrapper records references, adaptations, actual parameters and mechanism/profile hashes in
`tgv_setup.json`; `launch.json` records the binary and input-file hashes.
The launcher also accepts `--gradients conservative_chain_rule` (default) or
`--gradients nodal_primitive` for reacting and nonreacting families. `--properties constant`
is restricted to nonreacting cases. These select the gradient/material model independently;
the chemistry projection/correction policy is fixed. See `OptimizedTransport.md` for the
shared packed kernels and the executed comparisons of both gradient options.
Regenerate all prepared inputs with `python3 verification/tgv/prepare.py`; this rewrites generated
PRM/profile/manifest files. Copy a PRM before making independent edits that should be preserved.
