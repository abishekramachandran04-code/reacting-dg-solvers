# MPI variant

The parent project is the original serial solver. This directory contains its
source, headers, cases, tests, verification drivers, tools, and derivation, with
MPI support added. Generated parent build products, virtual environments, and
simulation data are not duplicated. The directory names remain `include/` and
`source/`, matching the original project.

## Build and use in WSL

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
mpirun --bind-to none -np 4 ./build/reactive_euler_1d cases/h2o2_viscous_sipg.prm
```

`cells` always means the **global** cell count, regardless of the number of
ranks. For example, `cells 6144` gives 1536 cells per rank on four ranks.
Uneven partitions are supported; nine cells on four ranks give 3, 2, 2, 2 cells.
There must be at least one owned cell per rank. The polynomial degree, flux,
transport, limiter, characteristic boundary model, and ARK tableau use the
original solver's implementations.

## Communication and ownership

* `include/Parallel.h` and `source/MPI.cc` provide MPI lifetime, world-rank
  reductions, collection for output, and collective exception propagation.
* `DGOperator` constructs a contiguous local 1D mesh and owns only its cells,
  DoFs, element inverse mass matrices, and preconditioner blocks.
* Neighbor polynomial coefficients are exchanged with `MPI_Irecv`/`MPI_Isend`
  and completed with `MPI_Waitall`. Distinct directional tags support two ranks
  where both periodic neighbors are the same process. The periodic seam connects
  the final rank to rank zero. Characteristic conditions apply only to the two
  physical ends.
* Advection and SIPG/BR2 diffusion evaluate partition faces using halo states and
  gradients. Each rank accumulates only its owned residuals. Chemistry remains
  local to owned cells.
* WENO exchanges the stage polynomial before checking/reconstructing troubled
  cells. Its existing virtual subcells sample the immediate neighbor polynomial;
  it needs one halo cell at each end for every supported degree.
* `ParallelVector` stores owned entries in a deal.II vector. Dot products and
  norms are global, so Newton convergence, GMRES orthogonalization, Jacobian
  perturbation sizes, and line-search decisions are synchronized. The existing
  Newton-GMRES operator and element block preconditioner are retained.
* The CFL step uses the global minimum cell width and global maximum wave speed.
  A recoverable physics failure on any rank reaches every rank before a step is
  retried with a smaller shared timestep.
* Full fields are collected only for output/probe diagnostics. Rank zero writes
  CSVs and reports progress. The main evolution does not replicate the global
  mesh or global solution on each process.

Optional `changed_cell` probes use a global cell number on every rank. Their
diffusion support includes the adjacent cell across a partition or periodic seam.

The method uses the cached FE operator and assembled element matrices already
present in the serial solver. This is a synchronous MPI implementation.

## Short checks

```bash
cmake --build build --target reactive_euler_1d reactive_serial_reference reactive_mpi_tests -j2
python3 tests/run_mpi_smoke.py --ranks 1,2,4
ctest --test-dir build -R '^mpi_smoke_' --output-on-failure
```

`reactive_serial_reference` builds the untouched parent sources, placing its
executable in this directory's build folder. It is available while this folder
is beside the serial project. The Python smoke uses only the standard library,
tiny 4/9-cell meshes, and one short ARK step per case. It compares all CSV fields,
including both DG face traces, for LF/SIPG, LF/BR2, HLLC/SIPG, HLLC/BR2, periodic
and characteristic boundaries, degree-3 WENO, and HLLC low Mach. Logs and the
comparison report are in `verification/results/mpi_smoke/`.

The MPI CTest smokes check unequal local vector sizes, rank-local exception
recovery, and localized SIPG/BR2 diffusion support across ranks. They advance no
physical simulation. Existing copied regression tests can still run as single
process tests. The benchmark and flame Python launchers accept `--mpi-ranks`
(default 4); their meshes are global counts.

`python3 tests/run_mpi_driver_smoke.py` optionally reads the precomputed flame
and frozen-shock references in the parent project's results folder. It compares
one and four ranks for the output/diagnostic drivers: eight cells and four
picosecond-scale steps for the benchmark drivers, a projection-only flame check,
and one picosecond flame step. It generates no new reference simulations.

The implemented version passed 21 serial/MPI field comparisons and all three
MPI CTest smokes on 1, 2, and 4 ranks. The largest temperature difference in the
serial/MPI comparisons was approximately 3.2e-12 K. The four tiny diagnostic
driver comparisons also passed; their largest scaled difference was 5.3e-14.

These checks establish short serial/MPI agreement. They do not establish flame
or detonation benchmark accuracy or parallel scaling.
