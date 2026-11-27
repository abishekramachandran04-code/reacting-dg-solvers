# Why stock FLEXI is faster in the 8-cubed test

Historical investigation before the packed-workspace implementation on 2026-11-13.
The resulting optimizations are documented in `OptimizedTransport.md`.
During this investigation, production solver sources and binaries were kept
unchanged. FLEXI remains clean at commit
`8983bcb13f3fe8337bbef1cde672bc18221f0a1b`.

The measured gap is primarily the cost and organization of our viscous
residual. The constant-property end-to-end comparison took 75.22 s in our
solver and 9.72 s in FLEXI. Our 2938 steps versus FLEXI's 2800 differ by only
4.9%; most of the 7.74x wall-time ratio is per-step work.

## Measurements

Native component probes use 8^3 cells, p=1, constant air properties, LF and
SSPRK3, with four ranks and one thread per rank. They evaluate a fixed state
after 20 warmup steps, repeat each operation 30 times and use the slower rank's
elapsed time. Two measurements are summarized by their median. Allocation
counters count C++ `new` requests across all ranks. The profiling executable
links the existing production library; instrumentation adds some overhead.

| Operation | Median wall cost | Heap allocations across four ranks |
|---|---:|---:|
| One advection residual | 0.972 ms | 112,044 |
| One diffusion residual | 6.307 ms | 475,600 |
| One positivity call | 0.0306 ms | 4,136 |
| Timestep limits | 0.0623 ms | 8,208 |
| Complete SSPRK3 step | 21.923 ms | 1,779,476 |
| TGV diagnostics plus inventories | 0.688 ms | 14,360 |
| One solution halo exchange | 0.0145 ms | 20 |

An SSPRK3 step has three advection/diffusion residual pairs and four positivity
calls. Separately timed components therefore estimate diffusion at 86.3% of
step cost, advection at 13.3%, and positivity at 0.56%. These are component
estimates, not an additive traced accounting; they sum slightly above 100%.
The native step cost is close to the production sampled median of 23.18 ms.

The step requests 164,039,008 bytes cumulatively across four ranks. This is
allocation traffic, **not peak memory consumption or a leak**. Extrapolating
this fixed-state count to 2938 steps gives about 5.23 billion allocations and
482 GB of cumulative requests. Those extrapolations are not a direct count of
the complete evolving run.

Callgrind independently profiled one-rank residuals. Ours uses the fixed state;
FLEXI runs to t*=0.2 and collection is enabled only inside its DG residual.
FLEXI made 86 residual calls, including setup-related residual evaluations.

| Instruction/call metric | Our implementation | Stock FLEXI |
|---|---:|---:|
| `malloc` calls per combined residual | 573,513 | approximately 8.02 |
| Instructions per combined residual | 365.66 million | 18.34 million |
| Allocator share of diffusion instructions | 28.7% | — |
| Allocator share of combined residual instructions | — | 0.0027% |

Instruction counts and percentages are **not wall-time percentages** or a
predicted speedup. Five evolved fields in FLEXI versus six in our air model,
different RK3 formulas and different viscous implementations also remain.
The full instruction profiles, call counts, binary checks and caveats are in
`verification/validation/flexi_performance_20261113.json`.

## Concrete implementation differences

### 1. Repeated state and gradient reconstruction

Our diffusion residual calls `DGOperator::evaluate` 28,672 times per invocation
on 512 cells. There are only 4096 independent solution nodes. It evaluates
eight nodes and both sides of 24 face points per cell: 56 evaluations per
cell. Gradients are reconstructed even when the subsequent transport-cache
lookup finds a previously computed point. Neighbor gradients are repeatedly
reconstructed as well.

It calls `Transport::evaluate` 16,384 times. FLEXI computes volume primitives
and lifted gradients into persistent arrays, prolongs them to faces and then
reuses them in volume and surface flux kernels. Its element-local derivative
operations are tensor contractions with stored matrices.

### 2. Heap-allocated point data and map-based indexing

Our `State` is a `std::vector<double>`. The transport path creates vectors for
the primitive state, gradient maps, fluxes, species work and cache keys. The
key contains the conservative state plus three gradients and is built before
every cache lookup. `std::map` stores canonical face fluxes; `unordered_map`
stores primitive/transport records. They allocate, hash, compare, copy and
destroy small objects throughout each residual.

FLEXI allocates solution, primitive, gradient and face arrays at initialization.
It accesses known element/node/face indices directly. Its release build uses
stack arrays for many element-local flux temporaries and a compile-time number
of fluid variables. This exposes contiguous loops to compiler vectorization.

### 3. Empty matrix objects still have construction/destruction costs

`TransportPoint` embeds nine `dealii::FullMatrix` objects. The explicit path
avoids allocating their entries, but still constructs, moves and destroys
the objects. There is also an unused boundary `TransportPoint` constructed
inside each periodic face-point calculation.

One diffusion residual invokes the ordinary empty `FullMatrix` constructor
258,048 times and the observer-base destructor 405,504 times. Identified
FullMatrix/observer routines account for 7.31% of its instructions, separate
from allocator instructions. Avoiding numerical matrix entries did not remove
this object-management work.

### 4. Communication organization and checks

Our advection and diffusion functions exchange the same solution separately.
Both use blocking `MPI_Alltoallv` for halos and partition normal-flux corrections.
Successful collective error checks also perform reductions.

FLEXI posts neighbor receives/sends, computes local work while messages are in
flight, and finishes exchanges where the received traces/gradients are needed.
Its combined DG residual shares stage data between advection and diffusion.
These differences matter for scaling. However, our native step speeds up
3.43x from one to four ranks in this case, so communication alone does not
explain the present 7.74x cross-code gap.

### 5. Build flags are a secondary factor here

Our generated command contains `-O3` followed by dependency-supplied `-O2`,
so `-O2` takes effect. FLEXI uses `-O3 -march=native -mtune=native`.

An isolated executable recompiled DGOperator, ViscousDG, Physics, Transport
and Mesh with final `-O3 -march=native -mtune=native`. Its median step cost was
21.578 ms versus 21.923 ms, a 1.016x improvement. Residual norms differed by
2.2e-15 relatively. This limited experiment did not rebuild all dependencies,
and it was not installed as the production solver.

## Changes justified by this investigation

1. Introduce reusable packed arrays for primitives, gradients, transport data,
   nodal fluxes and face fluxes. Address them by known indices. Eliminate
   floating-point vector keys and per-point heap allocation.
2. Compute physical gradients once per solution node per residual and reuse
   their traces on both sides of every face.
3. Separate explicit transport data from optional constitutive matrices.
   Construct those matrices only when implicit/preconditioner code requests
   them. Avoid constructing boundary data for an internal periodic face.
4. Share stage data and communication between explicit advection and diffusion,
   then use nonblocking neighbor exchanges and overlap local work.
5. Use contiguous batches and directional matrix contractions; fix Release
   flag ordering as a smaller independent improvement.

These changes can retain the stored full mass/derivative/lifting matrices,
Newton-GMRES/Jv, assembled preconditioners and the campaign chemistry policy.
They do not require deal.II's MatrixFree framework. Numerical equivalence,
conservation and implicit regressions must accompany the later implementation.
The present investigation implemented only isolated profiling tools and reports.

## Source references

- Our hot paths: `source/ViscousDG.cc`, `source/Transport.cc`,
  `source/DGOperator.cc`, `include/Transport.h`, `source/Mesh.cc`.
- [FLEXI persistent arrays and combined residual](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/src/dg/dg.f90).
- [FLEXI directional volume contractions](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/src/dg/volint.f90).
- [FLEXI BR2 gradient reuse](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/src/dg/lifting/lifting_br2.t90).
- [FLEXI neighbor communication](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/src/mpi/mpi.f90).

The reproducible profiling tools and raw outputs are in
`build/profile_kernel.cc`, `build/profile_flexi_gap.py`,
`build/profile_flexi_callgrind.py`, `build/summarize_flexi_gap.py` and
`build/flexi_gap_profile/`. Callgrind 3.26.0 is installed in the WSL environment.
