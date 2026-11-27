# Reactive DG in three dimensions

Modular, matrix-based extension of `../abishek-dg-code`. Existing solver folders are untouched.
Initial mapping and chemistry projection/correction retain the latest 1020-run campaign policy.
The fluid operator was revised on 2026-11-13 using consistent full-mass nodal operators;
see `docs/ConsistentOperatorsWork.md` and `baseline_provenance.json`.

The solver uses Cartesian affine hexahedra, tensor-product Qp polynomials, three momentum
components, a dependent final species, direct Cantera properties, HLLC advection and primitive-variable
BR2 diffusion. It implements **LSERK2, SSPRK3, IMEX-CD and IMEX-C**. There is no WENO and no deal.II
MatrixFree framework. Newton–GMRES, directional Jacobian-vector products, dense point chemistry
Jacobians and cell-block preconditioners are retained.

The optimized transport kernels share reusable nodal/face data and nonblocking neighbor
exchanges. `Numerics/viscous gradients` selects `conservative_chain_rule` (default) or
`nodal_primitive`; the executable also accepts `--viscous-gradients <method>` after the PRM path.
Both methods support reacting and nonreacting flow with the same mixture transport and chemistry
framework. See `docs/OptimizedTransport.md` for equations, configuration and validation.

Gauss-overintegrated sampling and validation now use batched stored tensor
matrices, reusable buffers and matrix BR2 face contractions. TGV launchers expose
MPI binding and diagnostic cadence. See [OverintegrationPerformance.md](docs/OverintegrationPerformance.md)
for the bounded smoke results and the 16-cubed p=3 constant-property run command.
Periodic TGV diagnostics also record central-trace lifting-corrected enstrophy
alongside the original raw-gradient quantity. See
[LiftedTGVDiagnostics.md](docs/LiftedTGVDiagnostics.md) for definitions and validation.
Compressible and reacting 8-cubed Q1 startup inputs and bounded checks are described
in [CompressibleReactingTGVStartup.md](docs/CompressibleReactingTGVStartup.md).
Completed TGV runs also generate family-specific reference comparisons from
bundled, provenance-checked tables. See [TGVReferencePlots.md](docs/TGVReferencePlots.md)
for the sources, normalization and physical-model differences.

`Numerics/correction` (or executable/TGV option `--correction`) selects `aswin`
(default, existing clipping pathway) or `ching` (conservative positivity scaling).
The Ching-based option preserves pre-correction component means, includes
dependent N2, and may change fluid polynomial variation to restore the EOS.
It retains the existing stages and BR2; entropy bounding is not implemented.
See [ChingPositivity.md](docs/ChingPositivity.md) for the reference, adaptations and checks.

## Build

Requirements: C++17, CMake, MPI, deal.II >= 9.4, and Cantera C++ 3.2 with mixture-averaged transport.
Use the same compiler/ABI as those dependencies. Python is only needed for verification scripts.

From this folder, in the existing WSL/Linux environment:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCANTERA_ROOT=../abishek-dg-code/verification/aswin/cantera-install
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

The CMake helper also searches the existing sibling Cantera installation automatically. For a
standalone copy, supply its installation prefix explicitly. A shared library installation needs its
dependent libraries available to the runtime loader.

## Run

Paths inside parameter files are relative to the working directory. Run from this folder:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  mpirun --bind-to none -np 4 build/reactive_euler_3d cases/smoke.prm
```

Set `Time/integrator` to `lserk2`, `ssprk3`, `imex_cd` or `imex_c`.
`Time/dt = 0` selects adaptive stepping; a positive `dt` selects fixed stepping with no rejected-step
retry. `dt max` caps adaptive steps. Every final step is shortened to reach the requested end time.
Adaptive limits combine the explicit advection/diffusion rates, then apply the chemistry bound
and user cap appropriate to the split. Failed adaptive steps restore the saved state and halve
dt; the reduced cap grows by at most 5% per subsequent accepted step.

Each run writes `input.prm`, `configuration.json`, `history.csv`, `status.json`, nodal CSV snapshots,
rank-local VTU files and PVTU masters. Open `final.pvtu` in ParaView. `status.json` is complete only
after reaching the requested final time and successfully writing the final snapshot. Use a new
output directory for each run; direct execution replaces same-named output files.

## Numerical choices

| Component | Implemented configuration |
|---|---|
| Initial condition | Conservative nodal interpolation at tensor GLL support points; midpoint at p=0 |
| Evolution mass | Exactly integrated full element mass matrix |
| Fluid operator | Original matched full-mass GLL path, or selectable Gauss volume/face overintegration |
| Chemistry rule | Independent tensor Gauss rule; p+1 points per direction by default, higher counts selectable |
| Chemistry source | Full-mass projection into the DG space |
| Correction | Aswin species-only clipping/repair (default), or selectable Ching-based conservative positivity scaling |
| Advective flux | HLLC (default, admissibility-based LF fallback) or selectable local LF/Rusanov |
| Viscous operator | 3D tensor extension of the campaign primitive-variable primal BR2 form |
| Viscous gradients | Conservative chain rule (default), or selectable nodal primitive polynomial |
| BR2 eta | Configurable; automatic 2 at p=0 and 4 otherwise; updated low-Mach TGV driver uses 2 |
| Thermochemistry | Direct Cantera, formation energy retained |
| Transport | Full Stokes stress, heat conduction and corrected mixture-averaged species diffusion |

Projection and full mass remain fixed. The species-only Aswin extension is described in
[AswinThermalRepair.md](docs/AswinThermalRepair.md). Fluid and chemistry Gauss counts are
independently selectable. See
[Overintegration.md](docs/Overintegration.md) for configuration and the full-mass
volume/face implementation. `Numerics/flux` selects `hllc` or `lf`.
The frontend accepts degrees
0 through 6; the focused regression suite exercises degrees 0 through 3. Larger dense cell blocks
require appreciable memory at higher degree. The nodal volume operator and face lifting satisfy
the full-mass summation-by-parts identity. Directional differences preserve constant transverse fluxes.

## Thin slabs for planar cases

Use one periodic cell in z, an independent finite z thickness, w=0, and initial/boundary data uniform
in z. `cases/slab_2d.prm` is an example. The solver still advances the full 3D state and all Qp DOFs.
The complete 3D explicit stability restrictions, including the thin direction, still apply.
For a planar hotspot, supply a callback independent of z; the built-in `hotspot` initial condition
is spherical in all three coordinates.

## Layout

* `include/`, `source/`: physics, mesh/matrices, DG residuals, chemistry, implicit solves,
  time integrators, input and output.
* `cases/`: pinned Li-Dryer mechanism and starter parameter files.
* `tests/`: focused numerical tests and four-method MPI comparisons.
* `verification/`: reference inputs, independent Cantera reactor driver, spatial driver,
  temporal/refinement runners, case-matrix orchestration and diagnostics.
* `docs/`, `cmake/`, `tools/`: numerical/backend documentation, dependency discovery and comparison tools.

Starter case files are configurable inputs. They are not benchmark validation claims. The intended
user benchmark campaign is separate from the implementation checks. See `docs/Verification.md` and
`docs/FileManifest.md` for validation commands and the complete source inventory.

The built-in density wave is isobaric. The shear wave keeps the supplied density and temperature;
temperature waves and spherical hotspots heat the gas at fixed initial density. The C++ initial-data
callback accepts arbitrary 3D conservative fields, including fields exactly uniform through a slab.

## SSPRK3 Taylor-Green cases

`cases/tgv/` contains the low-Mach nonreacting LF/HLLC pair, compressible nonreacting HLLC and
compressible reacting HLLC at 32^3 and 64^3 cells. All select SSPRK3 with p=1 and history-only
output. See `docs/TGVBenchmarks.md` for primary references, physical/model adaptations, exact
initial fields, diagnostics and run commands. Prepared PRMs retain the t*=0.1 startup window;
the updated run driver defaults to t*=20. Use `--end-star 0.1` for a startup check.
The driver uses CFL 0.8 and BR2 eta 2 for low-Mach cases; other families retain CFL 0.15 and eta 4.
Stock FLEXI build and comparison commands are documented in `docs/ConsistentOperatorsWork.md`.
Nonreacting runs may select `--properties constant` to use reference-calibrated constant
thermodynamics/transport. The default remains Cantera. See `docs/ConstantProperties.md` for the
8^3 timing comparison, equations and passive-species assumptions.

```bash
python3 verification/tgv/run.py --family low_mach --cells 32 --dry-run
```

Initial-state-only mesh/order checks for compressible TGV are available through
`verification/tgv/initial_state.py` and the auxiliary `reactive_3d_tgv_initial` target.
See [TGVInitialStateAudit.md](docs/TGVInitialStateAudit.md) for analytic targets, the
8^3/16^3/32^3 p=1,2,3 results and commands; these checks advance zero timesteps.
