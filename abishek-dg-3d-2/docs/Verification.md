# Implementation checks and later benchmarks

Build with BUILD_TESTING enabled (the default). From the solver root:

```bash
ctest --test-dir build --output-on-failure
python3 tests/run_mpi_smoke.py --output build/mpi_smoke
python3 tools/check_cantera_backend.py
python3 tests/run_cli_tests.py --output build/cli_tests
```

The C++ suite checks arbitrary-normal HLLC, EOS/formation-energy accounting, direct Cantera rates,
reaction Jacobian derivatives, transverse shear and rigid rotation, corrected mixture diffusion,
full mass/projection matrices, latest species correction, free streams, periodic conservation,
affine-strain viscous consistency, projected chemistry stage residuals, Newton–GMRES against an
independently assembled dense Newton oracle, temporal refinement against Cantera CVODES, macrostep
preconditioner reuse, MPI halos and planar thin-slab dimensional reduction. Matrix/projection and
slab tests cover degrees 0 through 3. `ctest` repeats the complete suite on 1, 2 and 4 ranks.

The fourteenth test category covers independently selected Gauss fluid/chemistry
rules, polynomial source reproduction, an analytic weak volume/face identity,
periodic conservation, both gradient definitions, local reacting source projection
and coupled Newton/Jv. Thin-slab and in-flight MPI recovery tests exercise both
the GLL and Gauss paths. `tests/run_mpi_smoke.py` accepts
`--fluid-gauss-points 3 --chemistry-gauss-points 4` to compare the overintegrated
solver across MPI ranks, with `--reacting true|false` and both gradient options.

The Python MPI comparison runs a three-step smoke problem for all four integrators and compares
all nodal output fields across ranks. Its output validator checks completion, physical state
bounds, species closure and VTU/PVTU structure. Use a new output directory for each invocation.

Prepare optional tracer inputs and verify pinned reference asset hashes with:

```bash
python3 verification/reference_suite/prepare.py
```

The copied ignition/flame/PeleC reference assets retain their original provenance and do not
constitute new 3D benchmark results. The flame CSV can be extruded directly through the profile
initializer. The equal-property two-N2 tracer mechanism/profile is generated locally by prepare.py.

Two additional C++ validation executables are built:

```bash
# Independent Cantera constant-volume reactor comparison:
build/reactive_3d_reactor_reference cases/LiDryer.yaml imex_c 1 1e-9 10 build/reactor.csv
# Short periodic density-wave check: degree, cells/axis, axis, integrator:
build/reactive_3d_verification cases/LiDryer.yaml 2 4 0 ssprk3
```

`verification/reference_suite/run.py` runs any supplied PRM file with a chosen rank count/method.
`verification/timestepping/run.py` and `analyze.py` run fixed-dt refinements and report self-convergence.
`verification/regimes/run.py` executes only explicitly selected case/method/degree combinations;
its default case is smoke. `report.py` collects physical output checks and solver costs.
`verification/diagnostics/` provides periodic balance helpers and existing-output analysis.

For a parent 1D comparison, use identical nodal initial states, degree, mechanism, boundary data,
fixed timesteps and output times. Extrude Nx x 1 x 1 with periodic transverse boundaries. Compare
parent nodal CSV output with the new CSV using `tools/compare_1d_3d.py`; independent transverse
copies are checked against the same streamwise trace. Integrated 3D quantities must be divided
by the slab cross-sectional area before comparing with 1D integrals.
`tools/run_dimensional_reduction.py` automates three-fixed-step advection and equal-property tracer
comparisons against the existing parent reference executable for all four methods and p=0,1,2.
It writes only under the selected new output directory and records both executable hashes.

`validation_report.json` records the checks actually executed for the delivered implementation.
The larger starter cases and any user-supplied scientific benchmark campaign require separate
runs and assessment; their presence in cases/ does not imply they have been validated.

The TGV extension adds a named `taylor_green` category, bringing the suite to twelve categories
per rank. It checks the LF formula/selector, all eight prepared 32/64 input files, periodic analytic
states, physical reference Reynolds/Mach numbers, the reacting interface and small SSPRK3 updates.
It asserts that no implicit-stage workspace is allocated. `docs/TGVBenchmarks.md` describes the
separate benchmark workflow. `docs/ConsistentOperatorsWork.md` records the subsequent 32^3 p=1
startup, p=2/3 checks and 8^3 stock FLEXI comparison through t*=20. Full 32/64 t*=20 benchmark
campaigns remain separate from these implementation checks.

The optimized transport extension adds `gradient_options`, making thirteen categories per rank.
It checks the independently derived difference between the two gradient choices, reacting/nonreacting
transport consistency and p=1 Newton-GMRES/Jv with both methods. The MPI category also verifies
that posted face exchanges are completed on failure and can be reused after rejection.
`docs/OptimizedTransport.md` records the new shared workspace and its measured 8^3 results.
