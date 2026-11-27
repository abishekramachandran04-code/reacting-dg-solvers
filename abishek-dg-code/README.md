# MPI 1D reacting Navier–Stokes DG solver

**1D defaults:** direct Cantera C++ thermodynamics, chemistry and transport;
HLLC with LF fallback; BR2; exact element mass; quadrature-aware Aswin species correction;
polynomial-exact `p+1`-point Gauss chemistry.
See [quadrature and correction options](docs/QuadratureCorrection.md).
See [backend, compatibility and build instructions](docs/CanteraBackend.md).


For the coarse three-case comparison using Aswin's 9-species/21-reaction chemistry,
see [comparison commands and results](verification/aswin/README.md).

This is the MPI variant of the serial solver in the parent directory, preserving its `include/` and `source/` structure. It partitions the global 1D mesh across ranks and supports periodic/characteristic advection, SIPG/BR2 transport, degree-generic WENO, and the original IMEX ARK3 integrator. See [MPI implementation and short checks](docs/MPIImplementation.md) for ownership, communication, and validation details. `cells` is always the global cell count.

The deal.II FE solver describes a compressible ideal-gas mixture with Arrhenius chemistry. The [derivation](Reactive_Euler_DG_1D_Derivation.md) specifies the conservation laws, thermodynamics, transport, DG forms, and time integrator. Set **viscous sipg** or **viscous br2** for Navier–Stokes with heat conduction and molecular species diffusion. **viscous none** retains the reactive Euler mode.

The conservative state is \((\rho,\rho u,\rho E,\rho Y_1,\ldots,\rho Y_{N_s-1})\). NASA-7 formation enthalpy is included in total energy. The H₂/O₂ mechanism has 10 species and 29 reaction pathways, including elementary, third-body, and Troe falloff reactions. Inviscid interfaces can use local Lax–Friedrichs, HLLC, or the guarded low-Mach HLLC correction.

The viscous model uses \(\tau_{xx}=4\mu u_x/3\), Fourier conduction, corrected mixture-averaged diffusion with \(\sum_kJ_k=0\), and the enthalpy flux \(\sum_k h_kJ_k\). Both SIPG and BR2 use shared conservative face fluxes and adjacent-cell coupling. Cantera C++ supplies viscosity, thermal conductivity, mixture diffusion coefficients and species enthalpies directly from the [mechanism YAML](cases/h2o2.yaml). Existing transport-table paths are accepted for species-order compatibility checks; table values are not used at runtime.

## Build and run

The case parameter `correction conservative` (optional) selects species repair
with conserved cell averages and pressure-aware energy redistribution.
`correction aswin` (default) selects nodal species clipping and dependent nitrogen closure,
followed by species-only polynomial repair at chemistry/fluid evaluation points.
`correction aswin_nodal` retains the original nodal-only policy. Both retain
Gauss–Lobatto fluid volume quadrature; chemistry defaults independently to
`p+1` Gauss points. `correction species` retains the
previous species-only conservative repair. Face pressure preservation in the
new conservative mode requires degree at least two, a valid pre-repair pressure
target and an admissible undamped adjustment; interior pressure can still change.
See [the correction comparison](verification/aswin/README.md)
for the two-mode premixed runner and detailed limitations.

`mass_matrix exact` (default) uses the exactly integrated dense element mass;
`mass_matrix lobatto` uses Aswin's diagonal Gauss–Lobatto evolution mass.
The initial polynomial defaults to the same exact L2 projection in both modes;
WENO projection remains exact L2. The comparison driver exposes evolution mass as `--mass-matrix exact`
or `--mass-matrix lobatto`, independently of the correction choice.

The main executable accepts `projection l2` (existing default) or
`projection nodal` in its `.prm` file. The latter evaluates the supplied
conservative state at the DG support nodes (the midpoint for p=0, GLL nodes
for p>=1), independently of the evolution mass matrix. Primitive input is
converted through the existing Cantera backend before this mapping. Face
nodes sample the limit from inside their own cell, preserving separate
traces of a grid-aligned discontinuity. Species correction is a separate call.
Nodal mapping reproduces the supplied node states, but generally changes
the integrated initial inventories relative to conservative L2 projection;
it does not guarantee pressure accuracy between nodes or during evolution.
The reference-suite drivers expose the same choice as `--projection l2|nodal`.
Older specialized benchmark drivers retain their existing projection unless
they explicitly expose this option.

With deal.II installed and its CMake package visible:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j2
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
    python3 tests/run_mpi_smoke.py --ranks 1,2,4
    ctest --test-dir build -R '^mpi_smoke_' --output-on-failure
    mpirun --bind-to none -np 4 ./build/reactive_euler_1d cases/h2o2_viscous_sipg.prm
    mpirun --bind-to none -np 4 ./build/reactive_euler_1d cases/h2o2_viscous_br2.prm

The executable name is retained for compatibility; either viscous mode solves the reacting Navier–Stokes equations. [h2o2_strong_viscous.prm](cases/h2o2_strong_viscous.prm) exercises a larger initial temperature/composition jump. Existing Euler cases remain available. Results are per-cell CSV traces under cases/output/.

The transport table can be regenerated using Cantera 3.2:

    python3 tools/export_cantera_transport.py cases/h2o2.yaml cases/h2o2.transport
    python3 tools/check_cantera_transport.py cases/h2o2.yaml cases/h2o2.transport

The table records the species order and reference pressure. Its loader rejects a species-order mismatch. The mechanism converter remains:

    python3 tools/convert_cantera_h2o2.py cases/h2o2.yaml cases/h2o2.mech

## Verification

From WSL, in this project directory, run:

    bash verification/run_all.sh smoke
    bash verification/run_all.sh full

The script builds the code, runs CTest, checks the transport table against Cantera, compares the constant-volume reacting case with Cantera, solves a Cantera freely propagating H2/air reference flame, and runs the C++ numerical suite. It keeps every log in `verification/results/` and continues after an individual test failure. Cantera 3.2.0 is installed locally into `.validation_deps/` if needed.

The C++ suite tests periodic conservation, constant-state residuals, stationary HLLC contacts, SIPG/BR2 thermal decay and grid convergence, reactive ARK time order, WENO mean/admissibility and smooth refinement through degree 6, manufactured reacting Navier–Stokes residual refinement, a three-flux Riemann shock smoke test, and measured characteristic acoustic reflection for LF, HLLC, and guarded low-Mach HLLC. The Riemann and acoustic tests use frozen-composition inviscid explicit RK3 updates to isolate the spatial and boundary operators. The manufactured test measures the semidiscrete residual of the projected exact field; it is not a time-integrated solution-error study.

The full script runs `reactive_flame_resolved` at degrees 3 and 4 with 128, 256, 512, and 1024 uniform cells. The reference is projected in conservative variables using quadrature split at every Cantera grid point. Temperature, velocity, density, and species are compared at identical positions, and an interior steady residual is reported separately. The full script also runs a compact evolved-flame smoke test through multiple coupled IMEX steps. Run `python3 verification/run_flame_evolved.py --mode full` for SIPG/BR2, LF/HLLC, spatial and time-step self-convergence; see [the detailed instructions](verification/README.md). These short-time tests do not establish a converged laminar flame speed.

## ADG paper comparison

The user-run `reactive_adg_benchmark` target covers the ADG paper's Gaussian-hotspot
autoignition and H2/O2/Ar detonation examples with the current solver physics.
See [benchmark inputs, limitations, WSL commands, and report definitions](verification/adg/README.md).
It supports smoke, baseline, spatial and time refinement runs, and both SIPG and
BR2. Paper differences are reported separately from numerical health; the
supplied chemistry and some initialization/boundary inputs differ from the paper.

## Numerical structure

`time_integrator imex` remains the default. LSERK2/3/4, SSPRK3, both IMEX splits and four Strang combinations (SSPRK3 or diffusion-implicit ARK3 fluid, BDF or subcycled LSERK2 chemistry) are selectable. See [integrator choices and timestep estimates](docs/TimeIntegrators.md) and the [eight-scheme comparison driver](verification/timestepping/README.md). Existing configurations remain available.

The normal application now defaults to ARK3 with **chemistry implicit and advection plus all viscous/diffusive transport explicit**. Chemistry uses independent dense Newton/LU solves per DG cell with the selected mass and source quadrature. The automatic timestep includes an explicit diffusion estimate. Set `implicit_split coupled` to retain the previous global Newton–GMRES chemistry-and-transport mode. See [split equations, timestep estimate and short timing commands](docs/ChemistryImplicit.md).

Convective open boundaries use the existing locally linearized characteristic ghost state. The transport boundary setting **inlet_outlet** weakly prescribes inlet velocity, temperature, and composition from the left reference state, with zero diffusive flux at the right outlet. **zero_flux** applies natural zero transport flux at both ends. **boundary periodic** joins the two end cells for both inviscid and viscous fluxes. The verification suite measures acoustic reflection for the characteristic boundary with each available inviscid flux.

The compact subcell WENO limiter supports arbitrary nonnegative DG degree. For degree \(p>0\), it reads \(p\) virtual subcells from each immediate neighbor and the target cell mean, constructs degree-\(p\) candidate polynomials in frozen characteristic variables, and projects the weighted reconstruction back while preserving every cell mean. It calculates pointwise optimal weights when the coefficient-matching system has nonnegative weights; otherwise it uses positive binomial weights, preserving the DG degree's smooth order rather than the optimal \(2p+1\) reconstruction order. Degree zero needs no reconstruction. Positivity rescaling follows each accepted stage.

The tests cover thermo/chemistry identities, transport coefficients against an independent Cantera state, energy-flux composition, constant-state diffusion, periodic transport conservation with SIPG and BR2, WENO through degree 6, reacting ARK time refinement, manufactured residual refinement, Riemann conservation, and measured acoustic reflection. The supplied viscous cases also exercise the coupled ARK solve. New implicit-stage tests compare Newton–GMRES against a separately assembled dense Newton reference, compare cached FE evaluations against deal.II, and check numerical probes at zero species and 300 K. These new tests require execution on WSL; no pass is claimed yet.

## Case keys

**mechanism** names the converted SI chemistry file. **transport** names the SI transport table and is required when **viscous** is **sipg** or **br2**. **sipg_penalty** and **br2_eta** set face stabilization. **transport_boundary** is **inlet_outlet** or **zero_flux**. **boundary** is **characteristic** or **periodic**. **flux** is **lf**, **hllc**, or **hllc_lm**. **left** and **right** contain rho, u, T, and all species mass fractions in mechanism order; they are both initial states and characteristic references.

## Current scope

The optional conservative positivity repair first rescales offending species-density polynomials toward
their cell-average composition times the local density. It preserves each
species cell average and leaves density, momentum and total energy unchanged.
The final dependent species is the density remainder (N2 in these mechanisms);
an additional composition blend protects its nonnegativity. Factors are computed
from violated bounds. Full-state scaling with a thermodynamic line search is
reserved for density or NASA temperature-range failures. The correction checks
operator evaluation points and additional interior points; continuous polynomial
positivity at arbitrary degree and unconditional IMEX positivity are not claimed.
`reactive_positivity_tests` checks degrees 2, 3, 4, 6 and 8, conservation,
unchanged fluid variables during species repair, nitrogen closure and fallbacks.

The transport closure is corrected mixture-averaged diffusion without Soret, pressure diffusion, Dufour transport, or full multicomponent Stefan–Maxwell coupling. The derivation describes the multicomponent/Soret extension. The gas follows the ideal-gas NASA-7 model, and bulk viscosity is set to zero. Jacobian actions and point-local chemistry preconditioner derivatives are finite-differenced rather than analytic, and the positivity safeguard is evaluated at faces and a dense set of cell points.

The suite also advances a compact reacting viscous flame and checks spatial and temporal self-convergence. Runs before the Newton–GMRES adaptation exposed a nonmonotone SIPG/HLLC time sequence and a temporal failure; their spatial sequences decreased for all four SIPG/BR2 and LF/HLLC combinations. These results must be reevaluated after the solver change. Flame propagation speed remains unvalidated: that requires a longer, resolved evolution with matched transport and boundary models.
