cmake_minimum_required(VERSION 3.13)
project(reactive_euler_1d LANGUAGES CXX)
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(deal.II 9.4 REQUIRED)
deal_ii_initialize_cached_variables()
include(cmake/Cantera.cmake)
add_executable(reactive_euler_1d
  source/main.cc
  source/Mechanism.cc
  source/Parameters.cc
  source/Physics.cc
  source/Transport.cc
  source/Boundary.cc
  source/DGOperator.cc
  source/ViscousDG.cc
  source/ImplicitSolve.cc
  source/Limiter.cc
  source/IMEXARK3.cc)
target_include_directories(reactive_euler_1d PRIVATE include)
set_property(TARGET reactive_euler_1d PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_euler_1d)
enable_testing()
add_executable(reactive_mass_matrix_tests tests/MassMatrixTests.cc
  source/MPI.cc source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc source/Limiter.cc)
target_include_directories(reactive_mass_matrix_tests PRIVATE include)
target_compile_definitions(reactive_mass_matrix_tests PRIVATE REACTIVE_MPI_TEST)
set_property(TARGET reactive_mass_matrix_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_mass_matrix_tests)
target_link_libraries(reactive_mass_matrix_tests MPI::MPI_CXX)
foreach(ranks 1 4)
  add_test(NAME mass_matrix_smoke_${ranks} COMMAND ${MPIEXEC_EXECUTABLE}
    ${MPIEXEC_NUMPROC_FLAG} ${ranks} $<TARGET_FILE:reactive_mass_matrix_tests>
    ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.mech)
  set_tests_properties(mass_matrix_smoke_${ranks} PROPERTIES TIMEOUT 30
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;DEAL_II_NUM_THREADS=1")
endforeach()

add_executable(reactive_chemistry_split_tests tests/ChemistrySplitTests.cc
  source/MPI.cc source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc source/SplitOperators.cc
  source/Limiter.cc source/IMEXARK3.cc)
target_include_directories(reactive_chemistry_split_tests PRIVATE include)
target_compile_definitions(reactive_chemistry_split_tests PRIVATE REACTIVE_WITH_MPI REACTIVE_MPI_TEST)
set_property(TARGET reactive_chemistry_split_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_chemistry_split_tests)
target_link_libraries(reactive_chemistry_split_tests MPI::MPI_CXX)
foreach(ranks 1 4)
  add_test(NAME chemistry_split_${ranks} COMMAND ${MPIEXEC_EXECUTABLE}
    ${MPIEXEC_NUMPROC_FLAG} ${ranks} $<TARGET_FILE:reactive_chemistry_split_tests>
    ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.mech ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.transport)
  set_tests_properties(chemistry_split_${ranks} PROPERTIES TIMEOUT 30
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;DEAL_II_NUM_THREADS=1")
endforeach()
add_executable(reactive_positivity_tests tests/PositivityTests.cc source/Mechanism.cc source/Physics.cc)
target_include_directories(reactive_positivity_tests PRIVATE include)
set_property(TARGET reactive_positivity_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_positivity_tests)
add_test(NAME reactive_positivity COMMAND reactive_positivity_tests ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.mech)
add_executable(reactive_euler_physics_tests
  tests/PhysicsTests.cc
  source/Mechanism.cc
  source/Physics.cc
  source/Boundary.cc)
target_include_directories(reactive_euler_physics_tests PRIVATE include)
set_property(TARGET reactive_euler_physics_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_euler_physics_tests)
add_test(NAME reactive_euler_physics
  COMMAND reactive_euler_physics_tests ../cases/h2o2.mech)
add_executable(reactive_transport_tests
  tests/TransportTests.cc
  source/Mechanism.cc
  source/Physics.cc
  source/Transport.cc)
target_include_directories(reactive_transport_tests PRIVATE include)
set_property(TARGET reactive_transport_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_transport_tests)
add_test(NAME reactive_transport
  COMMAND reactive_transport_tests ../cases/h2o2.mech ../cases/h2o2.transport)
add_executable(reactive_dg_transport_tests
  tests/DGTransportTests.cc
  source/Mechanism.cc
  source/Physics.cc
  source/Transport.cc
  source/Boundary.cc
  source/DGOperator.cc
  source/ViscousDG.cc
  source/ImplicitSolve.cc
  source/Limiter.cc)
target_include_directories(reactive_dg_transport_tests PRIVATE include)
set_property(TARGET reactive_dg_transport_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_dg_transport_tests)
add_test(NAME reactive_dg_transport
  COMMAND reactive_dg_transport_tests ../cases/h2o2.mech ../cases/h2o2.transport)

add_executable(reactive_implicit_stage_tests
  tests/ImplicitStageTests.cc
  source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc
  source/Limiter.cc source/IMEXARK3.cc)
target_include_directories(reactive_implicit_stage_tests PRIVATE include)
set_property(TARGET reactive_implicit_stage_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_implicit_stage_tests)
add_test(NAME reactive_implicit_stages
  COMMAND reactive_implicit_stage_tests
    ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.mech
    ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.transport)

add_executable(reactive_verification
  verification/VerificationRunner.cc
  source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc
  source/Limiter.cc source/IMEXARK3.cc)
target_include_directories(reactive_verification PRIVATE include)
set_property(TARGET reactive_verification PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_verification)
add_test(NAME reactive_verification_smoke
  COMMAND reactive_verification smoke ../cases/h2o2.mech ../cases/h2o2.transport)

add_executable(reactive_flame_resolved
  verification/ResolvedFlame.cc verification/FlameReference.cc
  source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc
  source/Limiter.cc source/IMEXARK3.cc)
target_include_directories(reactive_flame_resolved PRIVATE include verification)
set_property(TARGET reactive_flame_resolved PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_flame_resolved)

add_executable(reactive_flame_evolved
  verification/EvolvedFlame.cc verification/FlameReference.cc
  source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc
  source/Limiter.cc source/IMEXARK3.cc)
target_include_directories(reactive_flame_evolved PRIVATE include verification)
set_property(TARGET reactive_flame_evolved PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_flame_evolved)

# User-run ADG-paper baselines. These deliberately are not CTest tests: the
# resolved reacting runs are expensive and require separately prepared CJ data.
add_executable(reactive_adg_benchmark
  verification/adg/BenchmarkRunner.cc verification/adg/BenchmarkConfig.cc
  verification/adg/Diagnostics.cc
  source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc
  source/Limiter.cc source/IMEXARK3.cc)
target_include_directories(reactive_adg_benchmark PRIVATE include verification/adg)
set_property(TARGET reactive_adg_benchmark PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_adg_benchmark)

# Each executable keeps the original modular sources; MPI is added here once.
add_executable(reactive_aswin_comparison
  verification/aswin/ComparisonRunner.cc
  source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc
  source/Limiter.cc source/IMEXARK3.cc)
target_include_directories(reactive_aswin_comparison PRIVATE include)
set_property(TARGET reactive_aswin_comparison PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_aswin_comparison)

foreach(target reactive_euler_1d reactive_euler_physics_tests reactive_transport_tests
    reactive_dg_transport_tests reactive_implicit_stage_tests reactive_verification
    reactive_flame_resolved reactive_flame_evolved reactive_adg_benchmark reactive_aswin_comparison)
  target_sources(${target} PRIVATE source/MPI.cc)
  target_link_libraries(${target} MPI::MPI_CXX)
endforeach()

# Reference executable uses the matching serial sources in the parent folder.
# It exists solely for short serial/MPI comparisons and writes no parent files.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../source/main.cc")
  set(serial_sources main Mechanism Parameters Physics Transport Boundary DGOperator
    ViscousDG ImplicitSolve SplitOperators Limiter IMEXARK3 LSERK ChemistryTimeStep)
  foreach(name ${serial_sources})
    list(APPEND serial_paths "${CMAKE_CURRENT_SOURCE_DIR}/../source/${name}.cc")
  endforeach()
  add_executable(reactive_serial_reference ${serial_paths})
  target_include_directories(reactive_serial_reference PRIVATE ../include)
  set_property(TARGET reactive_serial_reference PROPERTY CXX_STANDARD 17)
  deal_ii_setup_target(reactive_serial_reference)
endif()

add_executable(reactive_mpi_tests tests/MPITests.cc
  source/MPI.cc source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc source/Limiter.cc)
target_include_directories(reactive_mpi_tests PRIVATE include)
set_property(TARGET reactive_mpi_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_mpi_tests)
target_link_libraries(reactive_mpi_tests MPI::MPI_CXX)
foreach(ranks 1 2 4)
  add_test(NAME mpi_smoke_${ranks} COMMAND ${MPIEXEC_EXECUTABLE}
    ${MPIEXEC_NUMPROC_FLAG} ${ranks} $<TARGET_FILE:reactive_mpi_tests>
    ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.mech
    ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.transport)
  set_tests_properties(mpi_smoke_${ranks} PROPERTIES TIMEOUT 30
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;DEAL_II_NUM_THREADS=1")
endforeach()

foreach(target reactive_euler_1d reactive_mass_matrix_tests reactive_dg_transport_tests
    reactive_implicit_stage_tests reactive_verification reactive_flame_resolved
    reactive_flame_evolved reactive_adg_benchmark reactive_aswin_comparison reactive_mpi_tests)
  target_sources(${target} PRIVATE source/SplitOperators.cc)
  target_compile_definitions(${target} PRIVATE REACTIVE_WITH_MPI)
endforeach()

foreach(target reactive_euler_1d reactive_aswin_comparison)
  target_sources(${target} PRIVATE source/LSERK.cc source/ChemistryTimeStep.cc)
endforeach()

add_executable(reactive_lserk_tests tests/LSERKTests.cc
  source/MPI.cc source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc source/SplitOperators.cc
  source/Limiter.cc source/IMEXARK3.cc source/LSERK.cc source/ChemistryTimeStep.cc)
target_include_directories(reactive_lserk_tests PRIVATE include)
target_compile_definitions(reactive_lserk_tests PRIVATE REACTIVE_WITH_MPI REACTIVE_MPI_TEST)
set_property(TARGET reactive_lserk_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_lserk_tests)
target_link_libraries(reactive_lserk_tests MPI::MPI_CXX)
foreach(ranks 1 4)
  add_test(NAME lserk_${ranks} COMMAND ${MPIEXEC_EXECUTABLE}
    ${MPIEXEC_NUMPROC_FLAG} ${ranks} $<TARGET_FILE:reactive_lserk_tests>
    ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.mech ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.transport)
  set_tests_properties(lserk_${ranks} PROPERTIES TIMEOUT 30
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;DEAL_II_NUM_THREADS=1")
endforeach()

add_executable(reactive_cantera_backend_tests tests/CanteraBackendTests.cc
  source/Mechanism.cc source/Physics.cc source/Transport.cc source/Parameters.cc)
target_include_directories(reactive_cantera_backend_tests PRIVATE include)
set_property(TARGET reactive_cantera_backend_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_cantera_backend_tests)
add_test(NAME cantera_backend COMMAND reactive_cantera_backend_tests
  ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.yaml)
add_executable(reactive_ihme_benchmark verification/ihme/IhmeBenchmark.cc
  source/MPI.cc source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc source/SplitOperators.cc
  source/Limiter.cc source/IMEXARK3.cc source/LSERK.cc source/ChemistryTimeStep.cc)
target_include_directories(reactive_ihme_benchmark PRIVATE include)
target_compile_definitions(reactive_ihme_benchmark PRIVATE REACTIVE_WITH_MPI)
set_property(TARGET reactive_ihme_benchmark PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_ihme_benchmark)
target_link_libraries(reactive_ihme_benchmark MPI::MPI_CXX)
add_executable(reactive_ihme_spatial_tests tests/IhmeTests.cc
  source/MPI.cc source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc source/SplitOperators.cc
  source/Limiter.cc source/IMEXARK3.cc source/LSERK.cc source/ChemistryTimeStep.cc)
target_include_directories(reactive_ihme_spatial_tests PRIVATE include)
target_compile_definitions(reactive_ihme_spatial_tests PRIVATE REACTIVE_WITH_MPI)
set_property(TARGET reactive_ihme_spatial_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_ihme_spatial_tests)
target_link_libraries(reactive_ihme_spatial_tests MPI::MPI_CXX)
set(ihme_serial_paths "${CMAKE_CURRENT_SOURCE_DIR}/../tests/IhmeTests.cc")
foreach(name Mechanism Physics Transport Boundary DGOperator ViscousDG ImplicitSolve SplitOperators Limiter IMEXARK3 LSERK ChemistryTimeStep)
  list(APPEND ihme_serial_paths "${CMAKE_CURRENT_SOURCE_DIR}/../source/${name}.cc")
endforeach()
add_executable(reactive_ihme_serial_tests ${ihme_serial_paths})
target_include_directories(reactive_ihme_serial_tests PRIVATE ../include)
set_property(TARGET reactive_ihme_serial_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_ihme_serial_tests)
foreach(ranks 1 4)
  add_test(NAME ihme_spatial_${ranks} COMMAND ${MPIEXEC_EXECUTABLE}
    ${MPIEXEC_NUMPROC_FLAG} ${ranks} $<TARGET_FILE:reactive_ihme_spatial_tests>
    ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.yaml)
  set_tests_properties(ihme_spatial_${ranks} PROPERTIES TIMEOUT 60
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;DEAL_II_NUM_THREADS=1")
endforeach()
add_test(NAME ihme_serial COMMAND reactive_ihme_serial_tests ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.yaml)
set_tests_properties(ihme_serial PROPERTIES TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;DEAL_II_NUM_THREADS=1")

add_executable(reactive_reference_benchmark verification/reference_suite/Benchmark.cc
  source/MPI.cc source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc source/SplitOperators.cc
  source/Limiter.cc source/IMEXARK3.cc source/LSERK.cc source/ChemistryTimeStep.cc)
target_include_directories(reactive_reference_benchmark PRIVATE include)
target_compile_definitions(reactive_reference_benchmark PRIVATE REACTIVE_WITH_MPI)
set_property(TARGET reactive_reference_benchmark PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_reference_benchmark)
target_link_libraries(reactive_reference_benchmark MPI::MPI_CXX)

add_executable(reactive_balance_diagnostics
  verification/diagnostics/Runner.cc verification/diagnostics/Diagnostics.cc
  verification/diagnostics/DiagnosticOperator.cc
  verification/diagnostics/MomentumDiagnostics.cc
  source/MPI.cc source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc source/SplitOperators.cc
  source/Limiter.cc source/IMEXARK3.cc source/LSERK.cc source/ChemistryTimeStep.cc)
target_include_directories(reactive_balance_diagnostics PRIVATE include verification/diagnostics)
target_compile_definitions(reactive_balance_diagnostics PRIVATE REACTIVE_WITH_MPI)
set_property(TARGET reactive_balance_diagnostics PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_balance_diagnostics)
target_link_libraries(reactive_balance_diagnostics MPI::MPI_CXX)

# The spatial options are available to every DG driver and verification target.
get_property(ihme_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(ihme_target IN LISTS ihme_targets)
  get_target_property(ihme_sources ${ihme_target} SOURCES)
  foreach(ihme_source IN LISTS ihme_sources)
    if(ihme_source MATCHES "DGOperator\\.cc$")
      string(REGEX REPLACE "DGOperator\\.cc$" "IhmeDG.cc" ihme_dg "${ihme_source}")
      string(REGEX REPLACE "DGOperator\\.cc$" "IhmeLimiter.cc" ihme_limiter "${ihme_source}")
      target_sources(${ihme_target} PRIVATE ${ihme_dg} ${ihme_limiter})
      break()
    endif()
  endforeach()
endforeach()
add_executable(reactive_time_integrator_tests tests/TimeIntegratorTests.cc
  source/MPI.cc source/Mechanism.cc source/Physics.cc source/Transport.cc source/Boundary.cc
  source/DGOperator.cc source/ViscousDG.cc source/ImplicitSolve.cc source/SplitOperators.cc
  source/Limiter.cc source/IMEXARK3.cc source/LSERK.cc source/ChemistryTimeStep.cc
  source/IhmeDG.cc source/IhmeLimiter.cc)
target_include_directories(reactive_time_integrator_tests PRIVATE include)
target_compile_definitions(reactive_time_integrator_tests PRIVATE REACTIVE_WITH_MPI)
set_property(TARGET reactive_time_integrator_tests PROPERTY CXX_STANDARD 17)
deal_ii_setup_target(reactive_time_integrator_tests)
target_link_libraries(reactive_time_integrator_tests MPI::MPI_CXX)
foreach(ranks 1 4)
  add_test(NAME time_integrators_${ranks} COMMAND ${MPIEXEC_EXECUTABLE}
    ${MPIEXEC_NUMPROC_FLAG} ${ranks} $<TARGET_FILE:reactive_time_integrator_tests>
    ${CMAKE_CURRENT_SOURCE_DIR}/cases/h2o2.yaml
    ${CMAKE_CURRENT_BINARY_DIR}/time_integrators_${ranks}.csv)
  set_tests_properties(time_integrators_${ranks} PROPERTIES TIMEOUT 90
    ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;DEAL_II_NUM_THREADS=1")
endforeach()

# The former header-only dispatcher is now modular. Keep every existing
# executable/configuration and add the implementation to its consumers.
foreach(target reactive_euler_1d reactive_aswin_comparison reactive_lserk_tests
    reactive_ihme_benchmark reactive_ihme_spatial_tests reactive_reference_benchmark
    reactive_time_integrator_tests)
  target_sources(${target} PRIVATE source/TimeIntegrator.cc source/SSPRK3.cc source/ChemistryIntegrator.cc)
endforeach()
reactive_link_cantera_targets()
