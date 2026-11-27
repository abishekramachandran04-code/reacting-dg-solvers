# MPI ownership and communication

Cartesian cells are numbered lexicographically, x fastest, then y, then z. Ranks own balanced,
contiguous ranges of global cell IDs. The mesh supports independent physical lengths, counts and
periodicity flags in the three directions. At least one cell per rank is required.

Owned vectors contain component-major element coefficients. Each rank builds deduplicated lists
of remote face neighbors, grouped by owner. A setup exchange constructs the matching send lists;
subsequent residual evaluations exchange complete neighbor polynomials using MPI_Alltoallv.
The communication volume contains halo cells only, not a globally replicated solution. Face
quadrature points on opposite sides are paired by their tangential coordinates. A rank evaluates
each face needed by its owned cells and accumulates only owned residuals.

Each partition face has one shared conservative normal flux, owned by the cell whose positive
face it is. A second compact exchange sends those flux values to the adjoining rank. The recipient
replaces its provisional contribution and reapplies the cached mass inverse on affected cells.
This avoids rank-dependent Cantera UV inversion stopping tolerances creating a conservation
defect. Tangential/adjoint BR2 terms remain local, and their mean contribution vanishes. Periodic
two-cell axes use distinct positive-face cell IDs, so their two interfaces cannot collide.

`ParallelVector` retains deal.II local algebra while overriding global norms/dot products for
Newton–GMRES. Halo storage belongs to the mesh/operator, never to Krylov vectors. Global reductions
select time limits and convergence decisions. Local numerical exceptions are propagated by
`parallel::collective`, which broadcasts the first failing rank's message so retries stay aligned.

VTU snapshots are written per rank. PVTU masters reference those pieces. Nodal CSV snapshots gather
the owned coefficients for output; this global gather is outside the residual/Krylov path.

Tests exercise periodic neighbors in all axes, uneven five-cell partitions, self-neighbors in
one-cell periodic directions, exception propagation, conservative residuals, and 1/2/4-rank
agreement for all four integrators. No adaptive mesh refinement, curved cells, repartitioning or
unstructured mesh import is provided by this initial Cartesian 3D implementation.
