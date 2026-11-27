# Optional Ihme spatial treatments in the 1D solver

The new choices are `flux ihme_hybrid`, `reconstruction ihme_pressure`, and
`limiter_method ihme_weno`. Existing LF/HLLC/low-Mach HLLC, conservative
reconstruction, compact subcell WENO, SIPG/BR2, positivity corrections, and all
time integrators remain available. Existing defaults are unchanged.

The physical Cantera mechanism, thermodynamic inversion, chemical source,
transport coefficients and transport constitutive implementation are unchanged.
`Mechanism.cc`, `Physics.cc`, `Transport.cc`, and the chemistry-stage routines
are not replaced. The new code is in `Ihme.h`, `IhmeDG.cc`, and `IhmeLimiter.cc`.

## Spatial formulation and fallback

Based on Lv & Ihme, JCP 270 (2014), sections 4.1/4.3 and Algorithm 1:

1. Compute a cell-local effective sensible-energy ratio from first moments of
   pressure and species density, using the current Cantera model and its NASA-7
   reference enthalpy integration constants.
   No property evaluation is performed at 0 K. This numerical effective gamma
   is not a constant-gamma physical gas model.
2. Reconstruct neighboring ghost energies with the receiving cell's effective
   ratio, preserving physical rho, velocity, pressure and composition.
3. Evaluate two energy fluxes with the same physical HLLC wave fan. The other
   components use the existing physical HLLC result.
4. At a relative pressure jump above the configured threshold (default 0.25),
   use one common **existing conservative HLLC flux**. That function retains its
   original LF fallback. A failed double-flux/HLLC star check takes the same
   conservative HLLC/LF route. No new approximate LF implementation is substituted.

The sensor checks neighboring pressure jumps and within-cell nodal pressure
variation. MPI ranks exchange shock flags so a shared face makes the same
switch decision. Counters count local face evaluations, not globally unique
interfaces (an MPI interface is evaluated on both ranks).

## Adaptation to the existing RK/ARK framework

The paper freezes effective thermodynamics across its split fluid update and
then projects a relaxed energy. Our existing unsplit LSERK/ARK chemistry
handling is intentionally retained. The implementation therefore uses
**stage-local freezing and differential energy relaxation of the inviscid RHS**.
It is an adaptation of the paper's spatial construction, not a verbatim copy
of its Strang/SSPRK/BDF algorithm.

Write q_k=rho Y_k, K=m^2/(2 rho), and H=sum(hf0_k q_k). With frozen g,
the numerical energy is Ehat=H+K+p/(g-1). For an inviscid residual Rhat:

    pdot = (g-1) [Rhat_E - u R_m + (u^2/2) R_rho - sum(hf0_k R_qk)]
           + (g - cp/cv) p u_x

The last term retains Cantera's physical compressibility in smooth flow.
The actual total-energy RHS is obtained using Cantera derivatives:

    R_E = (cv/Rmix) pdot + u R_m - (u^2/2) R_rho
          + sum[(e_k - cv T R_k/Rmix) R_qk].

This mapping is applied to the **fluid RHS only**. Chemical and diffusive RHSs
are then added by the original time integrators. In particular a spatially
uniform reacting state has no new fluid contribution: there is no post-step
projection that changes a homogeneous chemical solve.

The route is quasi-conservative in energy. It records the difference from the
existing conservative HLLC energy residual. RK/ARK weights integrate that defect
into `numerical_energy_change`; the benchmark reports cumulative
`ihme_energy_change` and the remaining `energy_balance_after_ihme`.
These diagnostics must be inspected alongside accuracy/convergence.

## Pressure reconstruction

`ihme_pressure` interpolates pressure from physical nodal Cantera states, while
rho, momentum and species retain their conservative polynomials. Sampled energy
is reconstructed through the same Cantera EOS to match that pressure. This
prevents composition-dependent EOS inversion of a conservative energy polynomial
from introducing a new pressure extremum between otherwise smooth pressure nodes.

The energy gradient is differentiated consistently from p, rho and species,
including composition-dependent species energies and gas constants. MPI halo
gradients and gathered diagnostic samples use the same reconstruction. Cells
with a detected pressure discontinuity keep conservative reconstruction.
Numerical Jacobian probes retain the existing signed-composition extension;
accepted physical states use the normal Cantera path.

Reconstructed pressure does not guarantee nonnegative reconstructed species.
Raw negative species and invalid dense samples remain visible in diagnostics.

## Whole-polynomial characteristic WENO

`ihme_weno` uses the current cell and its two immediate neighboring polynomials;
it does **not** build subcells. Neighbor ghost energies use the receiving
thermodynamic reference before the characteristic transformation. All candidates
are recentered on the target mean. Jiang-Shu derivative smoothness indicators
give nonlinear weights; central/neighbor linear weights are 0.998/0.001/0.001.
Polynomial degree is generic. The existing troubled-cell detector is retained;
the paper does not fully specify a detector implementation in section 4.3.

The candidate is mapped back through Cantera and recentered to preserve every
physical conservative cell mean. If that produces inadmissible support states,
the candidate is backtracked toward the original admissible polynomial; this
preserves its mean. Backtracks are counted. This support-point safeguard is an
implementation addition, not a positivity theorem from Ihme's paper.

The independently selected positivity policy is still applied. With
`correction aswin`, nodal clipping remains enabled and can change species
averages when it is actually needed. The new WENO does not silently disable or
replace that option. The existing `conservative` and `species` policies remain
selectable. None of these tests establish pointwise admissibility everywhere.

Preserving physical cell means under the full nonlinear EOS also means that
limiting is not an unconditional pressure-equilibrium guarantee. The pressure
compatible ghost construction and reconstruction must be checked together on
each problem; the paper's claims are not assumed automatically for this adaptation.

## Selection

Case-file example:

    flux ihme_hybrid
    reconstruction ihme_pressure
    limiter 1
    limiter_method ihme_weno
    ihme_pressure_switch 0.25
    correction aswin

The paper benchmark driver accepts matching CLI options:

```bash
python3 verification/ihme/run.py --case premixed --mode baseline --ranks 4 \
  --integrator lserk2 --fixed-dt 4e-10 --final-time 1e-6 \
  --flux ihme_hybrid --reconstruction ihme_pressure \
  --limiter 1 --limiter-method ihme_weno --correction aswin
```

This example is a user-launched short trial, not a certified stable timestep or
a validated production run. The new flux does not modify characteristic BCs,
the physical transport closure, or resolve ambiguity in published species plots.

Focused tests are `reactive_ihme_spatial_tests` (MPI) and
`reactive_ihme_serial_tests` (serial reference, built from the MPI folder).
They exercise existing-flux fallback, reconstruction/gradient consistency,
five-step pressure-equilibrium advection, degree-generic WENO mean preservation,
and unchanged uniform chemistry with LSERK2/IMEX. They are not long flame tests.
