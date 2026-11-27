# Discontinuous Galerkin solvers for reacting flows

C++/MPI solvers for compressible reacting Navier–Stokes flow, built with
deal.II and Cantera. The project contains a one-dimensional solver with several
time integration schemes and its modular three-dimensional extension.

Developed by **Abishek Ramachandran, BITS Pilani**, during a research internship
in the **FLAME Laboratory, Indian Institute of Science, Bengaluru**, under
**Prof. Konduri Aditya**. The work builds on the laboratory's existing DG codes;
the original reference material and third-party attributions are retained.

## Current status

Status as of 27 November 2026:

| Component | Status |
|---|---|
| 1D reacting solver | Implemented, with numerical verification and comparisons of time integrators, thermochemistry and transport. See the detailed verification documentation for the scope of each check. |
| 3D nonreacting solver | Validated using low-Mach and compressible Taylor–Green vortex (TGV) tests and published reference comparisons. Completed nonreacting runs include 32³ elements at p=3 (128³ scalar DOFs), advanced to t*=20. |
| 3D reacting solver | Implemented; verification and validation are in progress. Reacting DNS validation is not yet established. |

TGV validation covers kinetic energy, enstrophy, dissipation diagnostics and
conservation. Both 128³-DOF nonreacting runs completed without rejected steps;
relative mass and total-energy changes were below 3×10⁻¹². Validation has a
defined scope: the tested resolutions retain quantitative reference differences,
especially in compressible dilatational dissipation. These results do not establish
grid-independent DNS accuracy. Plots and measured differences are in
[validation/tgv](validation/tgv/README.md).

## Repository structure

```text
.
├── README.md
├── .gitignore
├── .gitattributes
├── EXPORT_MANIFEST.json
├── abishek-dg-code/          # MPI 1D reacting solver
│   ├── CMakeLists.txt
│   ├── include/             # Interfaces and numerical/physical models
│   ├── source/              # DG operators, integrators and application
│   ├── cases/               # Mechanisms and parameter files
│   ├── tests/               # Numerical regression tests
│   ├── verification/        # Benchmark drivers and reference data
│   ├── docs/                # Equations, implementation and verification notes
│   ├── cmake/               # Dependency discovery
│   └── tools/               # Mechanism conversion and property checks
├── abishek-dg-3d-2/          # Current MPI 3D solver
│   ├── CMakeLists.txt
│   ├── include/
│   ├── source/
│   ├── cases/
│   ├── tests/
│   ├── verification/
│   ├── docs/
│   ├── cmake/
│   ├── tools/
│   └── hpc/pravega/         # PARAM Pravega Slurm workflows
├── include/                 # Original serial-reference headers
├── source/                  # Original serial-reference implementation
├── tests/IhmeTests.cc       # Serial comparison test used by the 1D build
└── validation/tgv/          # Selected completed-run plots and metrics
```

The root `include/`, `source/` and `tests/` files support the existing 1D
serial/MPI comparison targets, which refer to their parent directory. They are
retained so that these targets can be built without changing the solver sources.
Build each active solver from its own folder; there is no root build target.

## Numerical methods

Both solvers use conservative DG variables, direct Cantera thermodynamics,
kinetics and transport, formation energy, heat conduction, and corrected
mixture-averaged species diffusion. HLLC and local Lax–Friedrichs fluxes are
available. The current 3D transport discretization is BR2.

The implementation uses stored element matrices and an exactly integrated full
element mass matrix. Chemistry sources are projected into the DG polynomial
space. Implicit methods retain Newton–Krylov solves, Jacobian-vector products
and preconditioning; the deal.II MatrixFree framework is not used.

The 1D solver includes LSERK, SSPRK3, chemistry-only and coupled IMEX schemes,
and Strang splitting with explicit or adaptive BDF chemistry. See
[1D time integrators](abishek-dg-code/docs/TimeIntegrators.md).

The 3D solver uses tensor-product Qp elements on Cartesian hexahedra. It provides
LSERK2, SSPRK3, IMEX-C and IMEX-CD, selectable fluid overintegration, and
independent chemistry quadrature (p+1 Gauss points per direction by default).
It retains the Aswin correction and adds a selectable Ching-based conservative
positivity correction. There is no WENO in the 3D solver. Thin periodic slabs
allow planar cases to be run through the 3D formulation.

## Build

Use Linux or WSL with C++17, CMake, MPI, deal.II ≥9.4, and the Cantera C++
library. Python with Cantera, NumPy and Matplotlib is used by reference and
analysis scripts. The 1D BDF options also require SUNDIALS CVODE; see
[1D backend requirements](abishek-dg-code/docs/CanteraBackend.md).

From the repository root, after loading a compatible compiler/MPI environment:

```bash
export CANTERA_ROOT=/path/to/cantera-install
export DEAL_II_DIR=/path/to/dealii-install

cmake -S abishek-dg-code -B abishek-dg-code/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=mpicxx \
  -DDEAL_II_DIR="$DEAL_II_DIR" -DCANTERA_ROOT="$CANTERA_ROOT"
cmake --build abishek-dg-code/build --parallel 4

cmake -S abishek-dg-3d-2 -B abishek-dg-3d-2/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=mpicxx \
  -DDEAL_II_DIR="$DEAL_II_DIR" -DCANTERA_ROOT="$CANTERA_ROOT" \
  -DADG_NATIVE_OPTIMIZATION=OFF
cmake --build abishek-dg-3d-2/build --parallel 4
```

Detailed run and verification instructions:

- [1D solver](abishek-dg-code/README.md)
- [1D verification](abishek-dg-code/verification/README.md)
- [3D solver](abishek-dg-3d-2/README.md)
- [3D verification](abishek-dg-3d-2/verification/README.md)
- [TGV cases](abishek-dg-3d-2/cases/tgv/README.md)
- [PARAM Pravega workflows](abishek-dg-3d-2/hpc/pravega/README.md)

Installed dependencies, build trees, raw simulation outputs, temporary files and
transfer archives are excluded. Optional comparisons against the separate lab
reference code, PeleC or FLEXI require those external sources/executables and
any documented reference-generation steps. HPC scripts contain institution-specific
paths and allocation settings that must be adapted to another installation.

`EXPORT_MANIFEST.json` records the file selection and SHA-256 hashes of the
prepared local snapshot, before Git's text line-ending normalization. The
solver-specific provenance manifests describe historical development snapshots.
