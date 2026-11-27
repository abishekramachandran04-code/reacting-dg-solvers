# Direct Cantera backend for the 1D solver

The serial root and `abishek-dg-code` MPI solver use Cantera C++ directly for
thermodynamics, reaction rates and mixture-averaged transport. Each Mechanism
owns one Cantera Solution; execution inside a rank is single-threaded.

## Numerical configuration

The defaults are HLLC with the existing LF admissibility fallback, BR2,
the exact dense element mass matrix, and Aswin nodal species clipping with
dependent-species closure. In the MPI variant, the Aswin default now additionally
repairs interior species undershoots at the actual chemistry/fluid points,
and chemistry uses `p+1` Gauss points independently of the fluid rule.
The original nodal-only policy remains `aswin_nodal` in the MPI variant.
See [quadrature and correction details](QuadratureCorrection.md).
Explicit choices of LF, SIPG, other correction
policies, the Lobatto mass and the existing time integrators remain supported.
The independent-species state, formation energy in rhoE, corrected diffusion
flux with sum(J)=0, BR2/SIPG operators and characteristic boundaries remain
our numerical formulation. Cantera supplies physical properties and rates;
it does not perform an additional reactor integration inside an ARK stage.

## Property evaluation

- Physical states use `setMassFractions` and `setState_UV`, as in Aswin's code.
  Temperature, pressure, cp, cv and sound speed come from Cantera.
- Chemistry uses `getNetProductionRates`. Cantera's kmol-based source is
  multiplied by molecular weight in kg/kmol to obtain kg/(m^3 s).
- Viscosity, thermal conductivity and mixture diffusion coefficients come from
  the same Solution's mixture-averaged transport manager. Partial molar
  enthalpies are converted to J/kg for the species enthalpy flux.
- Numerical Jacobian probes alone use `setMassFractions_NoNorm`, preserving
  the existing smooth derivative through zero species. Accepted physical
  states still undergo the selected correction and admissibility checks.

## Inputs and compatibility

`mechanism` accepts a Cantera YAML file directly. Existing `.mech` inputs are
aliases for the same-stem `.yaml`/`.yml`, or the relative filename on a
`# cantera_yaml filename.yaml` line. Species order is checked against the
legacy export. **The YAML supplies runtime chemistry and thermodynamics**;
editing numerical coefficients only in `.mech` no longer changes the model.
The phase must be an ideal gas. The final species remains the dependent species
(N2 in the supplied air mechanisms).

The `transport` case key is optional. An existing `.transport` argument checks
the species-order header; none of its table values is used at runtime.
The Aswin preparation script now copies its complete mechanism to `aswin.yaml`.
Old prepared directories require that matching YAML beside `aswin.mech`.
Regenerate preparation data when changing the source mechanism.

## Build and short checks on WSL

The existing local Cantera installation is discovered automatically from
`abishek-dg-code/verification/aswin/cantera-install` (or the equivalent path
inside the MPI folder). Another installation can be selected with
`-DCANTERA_ROOT=/absolute/path/to/cantera-install`.

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
cmake -S . -B build-cantera -DCMAKE_BUILD_TYPE=Release
cmake --build build-cantera --target reactive_euler_1d reactive_serial_reference reactive_aswin_comparison reactive_cantera_backend_tests -j2
./build-cantera/reactive_cantera_backend_tests cases/h2o2.yaml
python3 tests/run_mpi_smoke.py --build build-cantera --ranks 1,4 \
  --cases hllc_br2 --corrections aswin --time-integrator lserk2
python3 verification/cantera/smoke.py --build build-cantera
```

The serial root can be configured and built in the same way. `build-cantera`
isolates the new executables from previous binaries; the usual `build` directory
also works after reconfiguration and rebuilding.

For the cross-code driver, the defaults are now `--schemes hllc_br2` and
`--corrections aswin`; `--schemes all` retains all four original spatial routes.
Use a new output directory for runs using this backend. The manifest and solver
summary identify `direct_Cantera` so native-backend results cannot be silently
resumed as new-backend comparisons.

This change does not add the proposed SSPRK3/BDF/Strang methods, change timestep
selection, or set up the Ihme-paper benchmarks.
