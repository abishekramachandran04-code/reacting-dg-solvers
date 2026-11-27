# Delivered file inventory

Paths are relative to abishek-dg-3d-2. Build/run products and Python caches are excluded.
source_manifest.json records current source/asset hashes. Historical pre-TGV validation is archived under verification/validation/.

| File | Contents |
|---|---|
| `.clang-format` | Consistent C++ formatting rules |
| `.gitignore` | Generated build/run/cache exclusions |
| `baseline_provenance.json` | Frozen numerical choices, parent source hashes and explicit 3D adaptations |
| `docs/ConsistentOperatorsWork.md` | SU2/FLEXI-informed operator corrections, measured timings, validation and cross-code comparison |
| `docs/ConstantProperties.md` | Optional constant nonreacting gas, calibration, passive-species assumptions and 8-cubed benchmark |
| `docs/FLEXIPerformance.md` | Measured viscous-kernel, allocation and instruction differences explaining the FLEXI performance gap |
| `docs/OptimizedTransport.md` | Shared packed transport, runtime gradient options, reacting compatibility and measured speedups |
| `docs/Overintegration.md` | Independent fluid/chemistry Gauss rules, full-mass volume/face integration and reacting-safe configuration |
| `docs/ChingPositivity.md` | Conservative positivity steps, paper reference, adaptations and usage |
| `source/ChingPositivity.cc` | Conservative density, all-species and full-state scaling around original means |
| `tests/ChingPositivityTests.cc` | Conservation, dependent species, thermal, high-order sampling and production-scatter checks |
| `tests/run_ching_smokes.py` | Ten-step hard-capped TGV conservation/MPI checks and optional saved-binary Aswin comparison |
| `verification/validation/ching_pathway_20261117.json` | Build, bounded smoke, conservation and unchanged-Aswin regression evidence |
| `cases/hotspot.prm` | Configured starter input: hotspot |
| `cases/inert_advection.prm` | Configured starter input: inert_advection |
| `cases/LiDryer.yaml` | Unmodified campaign-pinned nine-species mechanism |
| `cases/premixed_flame.prm` | Configured starter input: premixed_flame |
| `cases/slab_2d.prm` | Configured starter input: slab_2d |
| `cases/smoke.prm` | Configured starter input: smoke |
| `cases/tgv/air.yaml` | Two-species inert O2/N2 mechanism using the pinned species thermo/transport data |
| `cases/tgv/compressible_hllc_32.prm` | SSPRK3 p=1 TGV startup preset: compressible_hllc_32 (t*=0.1, histories only) |
| `cases/tgv/compressible_hllc_64.prm` | SSPRK3 p=1 TGV startup preset: compressible_hllc_64 (t*=0.1, histories only) |
| `cases/tgv/low_mach_hllc_32.prm` | SSPRK3 p=1 TGV startup preset: low_mach_hllc_32 (t*=0.1, histories only) |
| `cases/tgv/low_mach_hllc_64.prm` | SSPRK3 p=1 TGV startup preset: low_mach_hllc_64 (t*=0.1, histories only) |
| `cases/tgv/low_mach_lf_32.prm` | SSPRK3 p=1 TGV startup preset: low_mach_lf_32 (t*=0.1, histories only) |
| `cases/tgv/low_mach_lf_64.prm` | SSPRK3 p=1 TGV startup preset: low_mach_lf_64 (t*=0.1, histories only) |
| `cases/tgv/reacting_hllc_32.prm` | SSPRK3 p=1 TGV startup preset: reacting_hllc_32 (t*=0.1, histories only) |
| `cases/tgv/reacting_hllc_64.prm` | SSPRK3 p=1 TGV startup preset: reacting_hllc_64 (t*=0.1, histories only) |
| `cases/tgv/README.md` | SSPRK3 case matrix and links to definitions/references |
| `cases/tracer_diffusion.prm` | Configured starter input: tracer_diffusion |
| `cases/tracer.yaml` | Generated equal-property N2A/N2B Cantera mechanism |
| `cases/uniform_reactor.prm` | Configured starter input: uniform_reactor |
| `cases/viscous_diffusion.prm` | Configured starter input: viscous_diffusion |
| `cmake/Cantera.cmake` | Cantera installation discovery and C++ target linkage |
| `CMakeLists.txt` | MPI/deal.II/Cantera library, solver, validation drivers and CTest targets |
| `docs/CanteraBackend.md` | Implementation and usage documentation: CanteraBackend |
| `docs/FileManifest.md` | This complete delivered-file inventory |
| `docs/MatrixBasedImplementation.md` | Implementation and usage documentation: MatrixBasedImplementation |
| `docs/MPIImplementation.md` | Implementation and usage documentation: MPIImplementation |
| `docs/QuadratureCorrection.md` | Implementation and usage documentation: QuadratureCorrection |
| `docs/AswinThermalRepair.md` | Staged composition/thermal repair, invariants, feasibility bounds and failure diagnostics |
| `source/Positivity.cc` | Species-only polynomial repair and fixed-fluid temperature feasibility intervals |
| `source/CorrectionDiagnostics.cc` | Failed-cell coefficients, EOS reasons, RK context and split RHS snapshots |
| `docs/TGVBenchmarks.md` | TGV equations, primary references, model adaptations, resource estimates, diagnostics and commands |
| `docs/TGVInitialStateAudit.md` | Exact t=0 targets, initial interpolation convergence and zero-timestep commands |
| `verification/tgv/InitialState.cc` | Auxiliary initial-only executable using existing DG initialization and independent diagnostic quadrature |
| `verification/tgv/initial_state.py` | Mesh/order initial-state audit runner, quadrature convergence checks, report and plot |
| `docs/TimeIntegrators.md` | Implementation and usage documentation: TimeIntegrators |
| `docs/Verification.md` | Implementation and usage documentation: Verification |
| `include/Boundary.h` | Per-face inviscid and viscous data, characteristic/outlet/slip conditions |
| `include/ChemistryStage.h` | Persistent Newton-LU workspaces and analytic/fallback point Jacobians |
| `include/ChemistryTimeStep.h` | Latest cantera_bound estimates, checked coordinates and exact-state caching |
| `include/DGOperator.h` | Nodal initialization, sampling, conservative advection, chemistry and correction |
| `include/ElementMatrices.h` | Full mass/projection matrices and cached 3D volume/face basis data |
| `include/IMEXARK3.h` | Shared full-precision four-stage ARK tableau and two implicit splits |
| `include/ImplicitSplit.h` | Chemistry and coupled implicit split policy types |
| `include/ImplicitStage.h` | Scaled Newton/GMRES tolerances, registers and statistics |
| `include/InitialCondition.h` | Analytic, profile and TGV initial-field interface |
| `include/InitialProjection.h` | Fixed nodal-initialization policy type |
| `include/LSERK.h` | Campaign two-register LSERK2 |
| `include/MassMatrix.h` | Fixed exact-mass policy type |
| `include/Mechanism.h` | Direct Cantera ownership, species metadata, rates and constant-energy derivatives |
| `include/Mesh.h` | Cartesian hexahedral ownership, topology, halo exchange and shared normal fluxes |
| `include/Output.h` | Snapshot/cadence controls and generic/TGV history interface |
| `include/Parallel.h` | MPI sessions, reductions, collective exceptions and gather interface |
| `include/ParallelVector.h` | Owned deal.II vector algebra with MPI-global norms and inner products |
| `include/Parameters.h` | Strict parameter schema, mesh/time controls and frozen numerical settings |
| `include/Physics.h` | 3D EOS/source interface with HLLC and local LF/Rusanov flux selectors |
| `include/Positivity.h` | Latest quadrature-aware aswin clipping and composition-only interior repair |
| `include/SSPRK3.h` | Three-stage Shu-Osher SSPRK3 |
| `include/TaylorGreen.h` | TGV dimensional scales and analytic velocity/pressure interface |
| `include/TaylorGreenDiagnostics.h` | Kinetic energy, enstrophy, stress, pressure-work and heat-release diagnostic interface |
| `include/TimeIntegrator.h` | Four-method dispatch and split-specific explicit timestep restrictions |
| `include/TimeMethod.h` | Exactly four method selectors, timestep limits and statistics |
| `include/Transport.h` | Packed transport views, gradient selection and optional constitutive matrices |
| `include/Types.h` | 3D conservative component indices, points, velocities and gradients |
| `README.md` | Build/run commands, configuration, slab usage and directory guide |
| `source_manifest.json` | SHA-256 inventory of delivered source and assets, excluding recursive metadata |
| `source/Boundary.cc` | Per-face inviscid and viscous data, characteristic/outlet/slip conditions |
| `source/ChemistryTimeStep.cc` | Latest cantera_bound estimates, checked coordinates and exact-state caching |
| `source/DGOperator.cc` | Nodal initialization, sampling, conservative advection, chemistry and correction |
| `source/ElementMatrices.cc` | Full mass/projection matrices and cached 3D volume/face basis data |
| `source/FaceExchange.cc` | Precomputed canonical faces, nonblocking neighbor buffers and single-owner flux exchange |
| `source/FluidWorkspace.cc` | Shared packed transport, selectable gradients, reusable correction/chemistry buffers and timestep estimation |
| `source/Overintegration.cc` | Full-mass weak Gauss transport with BR2, reusable quadrature scratch and owner-computed MPI face fluxes |
| `source/IMEXARK3.cc` | Shared full-precision four-stage ARK tableau and two implicit splits |
| `source/ImplicitSolve.cc` | Global Newton-GMRES/Jv and assembled coupled cell-block preconditioning |
| `source/InitialCondition.cc` | EOS-consistent analytic/CSV/TGV initialization with optional flame profile |
| `source/LSERK.cc` | Campaign two-register LSERK2 |
| `source/main.cc` | Production parameter-driven MPI solver, adaptive retries and final-time control |
| `source/Mechanism.cc` | Direct Cantera ownership, species metadata, rates and constant-energy derivatives |
| `source/Mesh.cc` | Cartesian hexahedral ownership, topology, halo exchange and shared normal fluxes |
| `source/MPI.cc` | MPI initialization, rank control, reductions and collective error propagation |
| `source/Output.cc` | Optional CSV/VTU/PVTU snapshots, conserved inventories, TGV histories and status |
| `source/Parameters.cc` | Strict parameter schema, mesh/time controls and frozen numerical settings |
| `source/Physics.cc` | 3D EOS, normal HLLC/LF fluxes, admissibility fallback and chemistry |
| `source/SplitOperators.cc` | Checked point-coordinate chemistry stage solve and projected fallback |
| `source/SSPRK3.cc` | Three-stage Shu-Osher SSPRK3 |
| `source/TaylorGreen.cc` | Periodic three-dimensional Taylor-Green velocity and pressure fields |
| `source/TaylorGreenDiagnostics.cc` | MPI-global TGV observables using physical gradients and Gauss quadrature |
| `source/TimeIntegrator.cc` | Four-method dispatch and split-specific explicit timestep restrictions |
| `source/Transport.cc` | Full viscous stress tensor, heat/species diffusion and transport gradient chain rules |
| `source/ViscousDG.cc` | Primitive-variable BR2 residual and 3D diffusion timestep estimate |
| `tests/CanteraBackendTests.cc` | Independent Cantera EOS/source and reaction-Jacobian comparisons |
| `tests/ChemistrySplitTests.cc` | Projected stage residuals, fluid invariants and local Newton-LU execution |
| `tests/DGTransportTests.cc` | Free-stream, conservation, affine strain, high tensor modes and cross-stress dissipation |
| `tests/DimensionalReductionTests.cc` | Planar residuals on thin and ordinary-depth slabs through p=3 |
| `tests/GradientOptionTests.cc` | Independent gradient-definition example, reacting-switch consistency and selected-mode Newton/Jv checks |
| `tests/OverintegrationTests.cc` | Independent quadrature controls, exact weak-form checks, conservation, reacting projection and implicit/Jv validation |
| `tests/ImplicitStageTests.cc` | Newton-GMRES/Jv validation against an independent dense Newton oracle |
| `tests/MassMatrixTests.cc` | Full-mass inverse, GLL supports, tensor projection, face pairing and 3D SBP identities |
| `tests/MPITests.cc` | Three-axis/uneven halos, self-neighbors, collective exceptions and recovery from in-flight face errors |
| `tests/PhysicsTests.cc` | Arbitrary-normal flux, 3D energy, admissibility and slip-wall checks |
| `tests/PositivityTests.cc` | Nodal clipping, dependent-species rejection and interior mean preservation |
| `tests/run_cli_tests.py` | Fixed-step, incomplete-run, gradient/property selectors and obsolete-setting rejection checks |
| `tests/run_mpi_smoke.py` | Twelve short runs comparing all four methods across 1/2/4 ranks |
| `tests/TaylorGreenTests.cc` | LF formula, eight prepared cases, physical Re/Mach, periodic fields and SSPRK3 no-implicit-storage checks |
| `tests/TestRunner.cc` | Named/full numerical test suite driver |
| `tests/TestSupport.h` | Shared deterministic test states, assertions and mesh helpers |
| `tests/TimeIntegratorTests.cc` | Temporal refinement against Cantera CVODES and preconditioner reuse |
| `tests/TransportTests.cc` | Stress, heat/species diffusion and compact-versus-assembled constitutive tensor actions |
| `tools/check_cantera_backend.py` | Pinned mechanism checksum and independent backend test entry point |
| `tools/compare_1d_3d.py` | Matching-cell/nodal CSV comparison for 1D versus extruded 3D |
| `tools/run_dimensional_reduction.py` | 24 short p=0/1/2 advection/tracer regressions against the parent executable |
| `validation_report.json` | Executed build/test results, numerical comparisons and unchanged-parent evidence |
| `verification/diagnostics/analyze.py` | Existing-output diagnostic entry point |
| `verification/diagnostics/Diagnostics.cc` | Periodic conservative residual balance helper |
| `verification/diagnostics/Diagnostics.h` | Periodic conservative residual balance helper |
| `verification/diagnostics/run.py` | Selected case run with immediate physical/output diagnostics |
| `verification/README.md` | Verification workflow commands and preparation/run/analyze entry points |
| `verification/reference_suite/analyze.py` | Completion, state, inventory and VTU/PVTU output validation |
| `verification/reference_suite/Benchmark.cc` | Standalone independent Cantera constant-volume reactor comparison |
| `verification/reference_suite/common.py` | Parameter-file IO, checked launches, hashes and shared output readers |
| `verification/reference_suite/data/flame_initial.csv` | Pinned reference asset/provenance or generated tracer preparation data |
| `verification/reference_suite/data/flame.json` | Pinned reference asset/provenance or generated tracer preparation data |
| `verification/reference_suite/data/ignition_reference.csv` | Pinned reference asset/provenance or generated tracer preparation data |
| `verification/reference_suite/data/ignition.json` | Pinned reference asset/provenance or generated tracer preparation data |
| `verification/reference_suite/data/pelec_profiles.npz` | Pinned reference asset/provenance or generated tracer preparation data |
| `verification/reference_suite/data/provenance.json` | Pinned reference asset/provenance or generated tracer preparation data |
| `verification/reference_suite/data/tracer_initial.csv` | Pinned reference asset/provenance or generated tracer preparation data |
| `verification/reference_suite/data/tracer_provenance.json` | Pinned reference asset/provenance or generated tracer preparation data |
| `verification/reference_suite/prepare.py` | Pinned asset verification and equal-property tracer input generation |
| `verification/reference_suite/run.py` | Selected-PRM MPI runner with method/rank overrides |
| `verification/regimes/cases.py` | Starter-case registry |
| `verification/regimes/report.py` | Collected run validity, balance and solver-cost report |
| `verification/regimes/run.py` | Explicitly selected case/method/degree run matrix and status manifest |
| `verification/regimes/run.sh` | Checked shell entry point for the matching verification workflow |
| `verification/requirements.txt` | Python-only verification dependencies; not required by the C++ solver |
| `verification/run_all.sh` | Checked shell entry point for the matching verification workflow |
| `verification/tgv/analyze.py` | Physical-output checks, energy-rate/budget estimates and optional comparison plots |
| `verification/tgv/build_flexi.py` | Clean pinned upstream FLEXI build with BR2, GLL exact mass and standard DG |
| `verification/tgv/compare_flexi.py` | Matched-reference 8-cubed TGV runs, recorded model differences and kinetic-energy comparison |
| `verification/tgv/compare_properties.py` | Sequential repeated constant/Cantera/FLEXI comparison on the same 8-cubed mesh |
| `verification/tgv/data/reacting_profile.csv` | Mirrored 1025-row HP-equilibrium hydrogen/air temperature and mass-fraction profile |
| `verification/tgv/manifest.json` | Eight case definitions, dimensional scales, input hashes and declared adaptations |
| `verification/tgv/operator_stability.py` | Frozen acoustic Fourier-symbol SSPRK3 stability checks through p=3 |
| `verification/tgv/prepare.py` | Cantera reference scaling, mirrored HP flame profile and eight reproducible case files |
| `verification/tgv/references.json` | Primary scientific references and the setup elements drawn from each |
| `verification/tgv/requirements.txt` | TGV Python dependencies and optional plotting dependency |
| `verification/tgv/run.py` | SSPRK3 TGV launcher, read-only preflight, tiny smoke mode and provenance recording |
| `verification/tgv/sweep.py` | Sequential conservative Cantera low-Mach mesh/degree campaign, restartable attempts and full diagnostic plots |
| `verification/tgv/validation_report.json` | TGV setup/8-cubed smoke evidence; records that 32/64 simulations were not executed |
| `verification/timestepping/analyze.py` | Temporal self-convergence differences and observed orders |
| `verification/timestepping/check_mpi.py` | Shared MPI smoke-comparison entry point |
| `verification/timestepping/run_all.sh` | Checked shell entry point for the matching verification workflow |
| `verification/timestepping/run.py` | Four-method fixed-timestep refinement runner |
| `verification/validation/solver_20261112_ctest.log` | Historical pre-TGV CTest record |
| `verification/validation/solver_20261112_sources.json` | Historical pre-TGV source/asset checksums |
| `verification/validation/solver_20261112.json` | Historical pre-TGV solver validation snapshot |
| `verification/validation/solver_before_consistent_20261113.json` | Archived validation before the consistent-operator changes |
| `verification/validation/consistent_20261113.json` | Completed consistent-operator tests, timings and stock FLEXI comparison |
| `verification/validation/constant_properties_20261113.json` | Constant-model tests and repeated 8-cubed Cantera/constant/FLEXI measurements |
| `verification/validation/flexi_performance_20261113.json` | Native profiles, allocation counts, Callgrind results and unchanged-binary evidence |
| `verification/validation/packed_transport_20261113.json` | Optimized-solver tests, saved-solver comparison and both-gradient 8-cubed results |
| `verification/validation/tgv_sweep_20261113.json` | Nine-case preflight, two short campaign checks, plotting and resume verification |
| `verification/validation/tgv_failure_20261114.json` | Long p2 failure, captured nodal thermo violation, late-state half-CFL control and launcher error reporting |
| `verification/validation/overintegration_20261114.json` | Independent quadrature verification, retained-GLL comparison, MPI checks and overintegrated p2 TGV regression |
| `verification/VerificationRunner.cc` | Standalone periodic spatial/advection validation executable |
