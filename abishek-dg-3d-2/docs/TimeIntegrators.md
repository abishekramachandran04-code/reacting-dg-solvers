# Four time integrators

| Selector | Explicit part | Implicit part |
|---|---|---|
| lserk2 | Advection + diffusion + chemistry | None |
| ssprk3 | Advection + diffusion + chemistry | None |
| imex_cd | Advection | Coupled chemistry + diffusion |
| imex_c | Advection + diffusion | Chemistry |

LSERK2 retains the two-register campaign coefficients a=(0,-1/2), b=(1/2,1), c=(0,1/2).
SSPRK3 uses the three-stage Shu–Osher update with stage times 0,1,1/2.
LSERK2 and SSPRK3 share nodal/face data in a combined advection/diffusion residual; IMEX-C uses
the same explicit transport path. IMEX-CD keeps its explicit/implicit split while using the
same packed kernels. Every residual rebuilds its data for the current state, including Jv probes.
Both IMEX choices share the parent's four-stage third-order additive Runge–Kutta tableau, with
diagonal gamma=0.435866521508459. `include/IMEXARK3.h` carries its full precision coefficients.

IMEX-C fixes rho, all momentum components and total energy while solving species. It uses the
checked Gauss point-coordinate transform, analytic Cantera constant-volume derivatives with the
dependent-species and formation-energy chain rules, local LU and damped Newton updates. Point
workspaces persist across cells/stages. Exact identical point problems can be reused within a
stage; cache flags reset for the next stage. Previous-stage source predictors are used only when
they improve the residual. Without diffusion, IMEX-CD uses this same chemistry stage backend.

Fluid and chemistry quadrature are independently configured before evolution.
All four methods use the selected full-mass Gauss projection. Higher chemistry
point counts disable the point-coordinate shortcut and retain the projected
cell-polynomial solve. See `Overintegration.md`.

With diffusion active, IMEX-CD uses the coupled global Newton–GMRES solve described in
`MatrixBasedImplementation.md`. After a physical stage correction, both explicit and implicit
sources are reevaluated on the corrected state before subsequent stages and the final update.

The advection estimate sums `(abs(u_d)+c)/h_d` over three directions and applies `(2p+1)`.
Diffusion uses assembled scalar DG stencil row norms, the maximum sampled Cantera diffusivity
and a three-direction margin for transverse Stokes couplings. These are nonlinear resolution
estimates, not general stability proofs. The explicit chemistry estimate is the latest
`cantera_bound`: positive Collatz bounds on absolute point Jacobians in checked point coordinates,
or on the full projected majorant `abs(P) abs(J) abs(V)` otherwise. At most six iterations are
used; every iterate is already an upper bound. Exact-state caches reset on each estimate.

Adaptive dt combines the relevant explicit advection/diffusion rates as
`1/(1/dt_advection + 1/dt_diffusion)`, then applies the explicit chemistry bound and user's dt cap.
An implicit contribution has no explicit rate restriction. After a rejection the reduced cap
grows by at most 5% per accepted step. Fixed stepping bypasses the estimates and does not retry
a failed stage. Histories record individual limits, the combined bound and convective time.
There are no Strang/BDF, LSERK3/4 or extra selectable methods.
