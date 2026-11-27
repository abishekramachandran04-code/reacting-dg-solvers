# Element matrices and Newton–Krylov

`ElementMatrices` constructs conventional FEValues/FEFaceValues data on a reference hexahedron.
It stores full mass/inverse-mass/projection matrices, evaluation and derivative rows, face rows and
mean weights. Affine Cartesian Jacobians scale these cached matrices in each physical direction.
There are no MatrixFree, FEEvaluation or FEFaceEvaluation objects or matrix-free mesh/vector layouts.

Nonlinear physical fluxes and Cantera rates are evaluated at the fixed nodal/quadrature sets.
The fluid operator uses a matched full-mass nodal derivative and face lifting construction,
including full transverse face mass matrices. This replaces the original inconsistent pairing
of diagonal GLL transverse weights with the full 3D mass inverse. Directional nodal flux differences
cancel states constant along that direction before division by its cell width.
The degree-zero specialization is the same face-flux finite-volume balance.
The transport RHS uses persistent packed nodal/face arrays and reusable cell scratch. Exact-state
reuse checks known tensor-line indices; no floating-point hash keys or map caches are used in
this path. Each residual rebuilds its data, including Newton/Jv probes. Neighbor face exchanges
overlap local face calculations and retain a single owner flux. The earlier profiling cache
setting `ADG_TRANSPORT_CACHE_POINTS` is no longer used.
Interior traces use the same flux interpolant as the volume term. Explicit constitutive actions
use compact scalar contractions without constructing empty matrix objects. Full constitutive
matrices are created on request for implicit preconditioning and tested against those contractions.
`Numerics/viscous gradients` selects the retained conservative chain rule or nodal interpolation
and differentiation of Z. See `OptimizedTransport.md` for the runtime interface and data flow.

BR2 uses Z=(u,v,w,T,X_independent). Transport supplies the full tensor
`G_d = sum_j B[d][j] dZ/dx_j`. This includes transverse stresses, Stokes' 2/3 trace term, conduction
and species-enthalpy transport. Interior normal penalties extend the campaign's
`eta*(p+1)^2/4 * (B_nn_L/h_L + B_nn_R/h_R) [Z]`, with the matching half adjoint-consistency term.
Prescribed viscous boundaries use the one-sided full penalty/consistency form.

IMEX-CD solves `U-known-alpha*(R_diff(U)+R_chem(U))=0` using scaled Newton–GMRES. Its component
scale is `S_i=max(1,abs(known_i))`. The directional Jacobian action is

`J_s v = v - alpha S^-1 (R_I(U+epsilon S v)-R_I(U))/epsilon`.

The perturbation uses the parent's 1e-7 scale, global infinity norms, signed/shrunk probes at
thermodynamic endpoints, and a residual-decreasing line search. GMRES norms and inner products
are MPI-global over owned coefficients. No global Jacobian assembly is required for this solve.

The preconditioner **is assembled**: each dense cell block contains all components and all basis
coefficients. Frozen transport tensors include the exact conservative-to-Z gradient chain rule;
chemistry uses Cantera's constant-energy species Jacobian with finite-difference fallback and
fluid-column derivatives. Scalar geometry matrices are cached by boundary pattern. Blocks are
scaled before inversion, stored as physical inverses and applied with the current Newton scale.
One preconditioner is frozen per ARK macrostep and reused across its three implicit stages.

IMEX-C retains batched quadrature-point chemistry Jacobian matrices and Newton–LU solves. The full
projected element Jacobian remains the fallback. This implementation does not require explicit
SIMD Cantera lanes; Cantera calls are serial within each MPI rank, as in the parent solver.
