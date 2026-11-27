# Nonreacting Taylor–Green vortex validation

The three-dimensional nonreacting solver has been validated using periodic
Taylor–Green vortex cases at Re=1600, including low-Mach and Mach-0.5 flow.
The saved comparisons document both agreement and remaining discrepancies.
Reacting-flow validation is a separate, ongoing effort.

## Completed 128³-DOF cases

Both cases use 32³ elements, p=3, SSPRK3, BR2, full element mass matrices,
Cantera properties, and fluid overintegration with six Gauss points per direction.
Here, 128³ counts scalar spatial DOFs, not the total number of conserved unknowns.
They were run on PARAM Pravega with 1056 MPI ranks.

| Quantity | Low-Mach LF | Compressible HLLC |
|---|---:|---:|
| Final convective time t* | 20 | 20 |
| Accepted steps | 34,890 | 50,964 |
| Rejected steps | 0 | 0 |
| Final nondimensional kinetic energy | 0.01876059 | 0.02047920 |
| Raw enstrophy peak | 8.601716 | 8.398997 |
| Lifted enstrophy peak | 8.602494 | 8.274966 |
| Relative mass change | −1.713×10⁻¹² | −2.289×10⁻¹² |
| Relative total-energy change | 1.166×10⁻¹² | 1.912×10⁻¹² |

Neither correction modified states in these two completed runs. The compressible
case selected the Ching correction and an air mechanism valid down to 200 K;
the result therefore does not demonstrate limiter activation or establish which
setup change resolved the earlier coarse-grid failure.

## Comparisons and limits

![Low-Mach refinement comparison](low_mach_8_16_32_comparison.png)

The low-Mach comparison includes 8³, 16³ and 32³ elements, all at p=3.
The full-history relative L2 enstrophy difference decreases from about 55.4% to
31.8% to 11.0%. At 32³ elements the kinetic-energy difference is about 3.22%
in relative L2, with excessive late-time decay. Kinetic-energy agreement is
not monotonic under refinement.

![Compressible reference comparison](compressible_reference_comparison.png)

For the 32³-element compressible case, kinetic-energy relative L2 difference
is about 2.68%. Lifted solenoidal dissipation differs by about 11.5% in relative
L2; the lifted dilatational peak is about 4.27 times the reference peak. The
reference and solver use different thermodynamic/transport models. These
comparisons support the current validation status at the tested resolution,
while identifying quantities requiring further investigation.

![Conservation and run health](production_health.png)

Raw and central-trace-lifted gradient diagnostics are distinct. Neither is an
exact discrete kinetic-energy budget including every DG interface contribution.

`metrics.json` and `reference_errors.csv` contain the numerical comparisons.
Raw simulation dumps are intentionally excluded from this source repository.

## References

- Low-Mach comparison: the [FLEXI-distributed Re=1600 DNS table](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/tutorials/taylorgreenvortex/dns.csv).
  Its generating grid is not identified by the source table.
- Compressible comparison: the Mach-0.5 curves from
  [Dzanic, Trojak and Martinelli (2025)](https://arxiv.org/abs/2507.07213),
  *Direct numerical simulations of the supersonic Taylor–Green vortex via the Boltzmann equation*.
- Reference table hashes, digitization details and normalization are retained in
  [the reference registry](../../abishek-dg-3d-2/verification/tgv/data/references/registry.json).
