# Chemistry-only implicit ARK3

The normal serial and MPI applications now default to `implicit_split chemistry`.
The Aswin comparison driver also defaults to this split. Existing specialized
verification executables retain their explicitly selected or historical split.

The four-stage ARK3 tableau is unchanged. The two right-hand sides are

```
explicit: advection + viscosity + heat conduction + species diffusion
          + diffusing-species enthalpy
implicit: Arrhenius chemistry
```

Set `implicit_split coupled` in a case file, or `--implicit-split coupled` in
`reactive_aswin_comparison`, to retain the previous chemistry-and-transport
implicit solve as a timing control. LF/HLLC, SIPG/BR2, thermodynamics,
transport coefficients, boundary conditions, positivity correction and the
selected mass matrix are shared by both modes.

## Cell-local chemistry

For each stage the species coefficients in one cell solve

```
y - y_known - alpha * P * omega(Phi*y; rho, momentum, rhoE) = 0
P[a,q] = sum_b M_inverse[a,b] * h * w[q] * Phi[q,b]
J[(k,a),(l,b)] = delta[k,l]*delta[a,b]
                - alpha*sum_q P[a,q]*domega_k/dy_l[q]*Phi[q,b]
```

Density, momentum and total energy are fixed during this solve. Formation
energy is already included in total energy, so chemistry changes temperature
through the equation of state; no extra chemical energy source is added.
The dependent nitrogen fraction and the temperature dependence of the rates
are included in the point Jacobian evaluations.

The exact mass matrix generally couples nodes even with nodal source
quadrature. These couplings are retained. This is a small dense Newton/LU
solve per **cell**, not an independent reactor at each node. Work buffers are
reused across cells, and Jacobian columns do not copy the global solution.
The default local residual threshold is `1e-13 + 1e-12*initial_residual` in
species density units. Physical stage corrections are applied as before.

MPI ranks solve their owned cells independently. One collective checks for
failure at the end of the stage; there are no global Krylov products or
chemistry halo exchanges. Explicit transport still exchanges adjacent cells.
The logged Newton count sums the maximum cell iteration count at each stage;
GMRES and preconditioner counts are zero in chemistry mode.

## Explicit timestep estimate

```
dt_advection = CFL * h_min / ((2*p+1) * max(abs(u)+c))
dt_diffusion = diffusion_CFL * h_min^2 / (DG_bound * max_diffusivity)
dt           = 1 / (1/dt_advection + 1/dt_diffusion)
```

The diffusion safety factor defaults to 0.5 and is configurable with
`diffusion_cfl` / `--diffusion-cfl` in (0,1]. The reference DG bound uses the
actual degree, source/volume quadrature, selected inverse mass, SIPG/BR2
penalty and physical boundary type. It is the absolute row-sum bound of a
unit-diffusivity scalar DG stencil. Thermal diffusivity uses lambda/(rho*cv),
longitudinal momentum diffusivity uses 4*mu/(3*rho), and the independent
mole-fraction diffusion block is bounded by its infinity norm. Volume and
face samples, and all MPI ranks, contribute to the maximum.

This is a conservative **frozen-coefficient stability estimate**, not an exact
maximum admissible timestep or a proof of nonlinear positivity. The existing
step rejection/halving remains active. The diffusion restriction scales as
h squared and can outweigh the saving from removing the global implicit
solve on very fine meshes. No chemistry stability cap is added.

## Small checks and timing

Build `reactive_chemistry_split_tests`. It checks local stage residuals through
degree 6, both mass matrices and both source quadratures, agreement with the
old solver for chemistry alone, fixed rho/momentum/energy, h squared scaling,
explicit viscous decay, periodic conservation and zero global GMRES work.
`tests/run_mpi_smoke.py --implicit-split chemistry` compares serial and MPI
fields. These are small checks, not long combustion validation runs.

The comparison driver's `history.csv` records advection/diffusion limits,
Newton/GMRES counts and phase timers at every accepted step. Its summary
records the split and accumulated solver-step wall time (including timestep
selection and retries). Phase totals include accepted attempts only.

Use `--implicit-splits coupled,chemistry` with `run_all.sh` for matched-duration
comparisons against Aswin and between our two splits. `timing.csv` reports
both process and solver-step speedups against the matching coupled run.
`comparison.json` also records final profile differences between the splits.

`verification/aswin/compare_splits.py --saved-case DIRECTORY` provides a
short timing probe from an existing premixed initial state without rerunning
Aswin. It defaults to 20 ns, 4 ranks and at most 200 steps per variant. Speedup
is measured for the same physical duration, including any extra explicit
diffusion steps; short process timers can be dominated by MPI startup.
