# Compressible TGV initial-state audit

This audit constructs the actual conservative DG initial field and evaluates diagnostics at
exactly t=0. It makes no residual, chemistry-stage or time-integrator calls. The production
solver executable, library, numerical operators and existing completed histories are unchanged.
The auxiliary CMake target is `reactive_3d_tgv_initial`.

## Setup and exact values

The input is `cases/tgv/compressible_hllc_8_p1.prm`, with only the mesh, degree, quadrature
counts and output location changed. The settings retain Cantera air, M=0.5, Re=1600,
uniform initial temperature T0=350 K, conservative nodal interpolation and exact full mass.
The initial fields are defined in `source/TaylorGreen.cc` and `source/InitialCondition.cc`:

\[
u=U_0\sin X\cos Y\cos Z,\quad v=-U_0\cos X\sin Y\cos Z,\quad w=0,
\]
\[
p=p_0+\frac{\rho_0U_0^2}{16}(\cos 2X+\cos 2Y)(\cos 2Z+2),\quad
\rho=\rho_0p/p_0,\quad (X,Y,Z)=(x,y,z)/L_0.
\]

Integrating over the periodic cube [0,2 pi L0]^3 gives the exact t=0 targets:

| Quantity | Definition | Exact value |
|---|---|---|
| Kinetic energy K* | `<rho |u|^2> / (2 rho0 U0^2)` | 0.125 |
| Unweighted enstrophy Omega* | `<|curl u|^2> L0^2 / (2 U0^2)` | 0.375 |
| Solenoidal dissipation proxy epsilon_s* | `<mu |curl u|^2> / (rho0 U0^3/L0)` | 0.75/Re = 0.00046875 |
| Dilatational dissipation proxy epsilon_d* | `(4/3)<mu (div u)^2> / (rho0 U0^3/L0)` | 0 |
| RMS divergence | `sqrt(<(div u)^2>) L0/U0` | 0 |
| Temperature | Cantera conservative-to-primitive recovery | 350 K |

These targets follow directly from the configured analytic initial field, rather than a
digitized time-history reference. The pressure-dependent density term integrates to zero
in K*. Initial viscosity is constant because the analytic temperature and composition are
uniform. In the interpolated DG field, the audit evaluates the local Cantera viscosity,
including any temperature interpolation error.

## Procedure

The nine primary cases use 8^3, 16^3 and 32^3 elements, each at p=1,2,3, with six core-bound
MPI ranks and one thread per rank. Scalar DOFs are `[n(p+1)]^3`. Fluid quadrature is 3,4,6
Gauss points per direction and chemistry quadrature is p+1, as in the current case driver.
No chemistry is advanced.

The auxiliary driver calls the existing initializer, positivity correction, production TGV
diagnostics and periodic velocity-gradient lifting. It then integrates the same field with
a separate Gauss rule of 2p+4 points per direction. This larger rule is for the audit only;
it changes no solver setting. On 8^3 p=1 and p=3, a second audit using 2p+6 points verifies
quadrature convergence. Sampled temperature extrema depend on this sampling grid; RMS
temperature error is the integrated comparison.

The conservative chain rule is used for velocity gradients. Both raw and lifted diagnostics
are recorded. The initial nodal field is continuous across matching faces, so the central
trace lifting vanishes to roundoff at t=0. HLLC and LF consequently have identical initial
diagnostics; their numerical fluxes are never evaluated by this check.

## Results, 2026-11-16

Full records and a convergence plot are in `results/tgv_initial_state_checked_20261116`.
All errors below use the independent higher-quadrature diagnostics. Relative errors are
signed; epsilon_d* has a zero target and is reported absolutely.

| Elements | p | Scalar DOFs/axis | K* error (%) | epsilon_s* error (%) | epsilon_d* |
|---|---:|---:|---:|---:|---:|
| 8^3 | 1 | 16 | -26.5177 | -23.9624 | 1.043e-5 |
| 8^3 | 2 | 24 | -0.231220 | -0.188184 | 1.630e-7 |
| 8^3 | 3 | 32 | -0.000904422 | -0.000273593 | 2.122e-9 |
| 16^3 | 1 | 32 | -7.42010 | -6.58996 | 3.115e-6 |
| 16^3 | 2 | 48 | -0.0147608 | -0.0119069 | 1.048e-8 |
| 16^3 | 3 | 64 | -0.0000144438 | -0.00000397627 | 3.631e-11 |
| 32^3 | 1 | 64 | -1.90916 | -1.68765 | 8.145e-7 |
| 32^3 | 2 | 96 | -0.000927363 | -0.000746582 | 6.601e-10 |
| 32^3 | 3 | 128 | -0.000000224595 | -0.0000000576666 | 5.770e-13 |

The 8^3 p=1 production diagnostics reproduce the completed compressible HLLC run's initial
row. Higher diagnostic quadrature changes its energy by about 3.86e-10 in absolute K*,
compared with an initial interpolation deficit of about 0.03315. Extra quadrature is not
the explanation for this initial deficit. The spurious divergence also comes from the
interpolated field, rather than time stepping. No species cells are corrected in any case.

At 16^3 p=3, the maximum sampled temperature error is about 0.00486 K, compared with
4.65 K at 8^3 p=1. Conservative interpolation does not preserve a constant reconstructed
temperature or zero velocity divergence between support nodes: momentum/density and
internal energy recovery are nonlinear operations. These errors converge rapidly with p.

At the same 64^3 scalar DOFs, 16^3 p=3 represents this smooth initial field much more
accurately than 32^3 p=1. This finding concerns the initial field. It does not establish
resolution of the later turbulent cascade, validate BR2 decay rates, or account for the
full numerical kinetic-energy budget. Physical dissipation proxies remain distinct from
total discrete kinetic-energy loss.

## Reproduction in WSL

```bash
cd "/mnt/e/DGFEM Combustion/abishek-dg-3d-2"
cmake -S . -B build
cmake --build build --target reactive_3d_tgv_initial -j 6
../.venv-adg/bin/python3 verification/tgv/initial_state.py \
  --cells 8 16 32 --degrees 1 2 3 --ranks 6 \
  --output "results/tgv_initial_state_$(date +%Y%m%d_%H%M%S)"
```

This command runs only initial-state checks. It cannot advance a simulation. The case
file retains a positive final time for compatibility with the shared parameter parser;
the auxiliary executable never uses that time setting. Validation and integrity evidence
are recorded in `verification/validation/tgv_initial_state_20261116.json`.
