# Handover checks, 28 October 2026

- `reactive_reference_benchmark`: Release build succeeded with installed
  deal.II and direct Cantera. Final build produced no compiler warnings.
- Three fast Python checks passed: ZND species-column comparison/invalid-data
  handling, CGS-to-SI conversion/transverse averaging, and planar input settings.
- All three DG cases completed **exactly five steps** on one and four MPI ranks,
  using actual prepared baseline initial-condition files. Their final fields
  passed the MPI equivalence check. Largest pressure differences: ignition
  0 Pa, flame 1.60e-10 Pa, detonation 7.45e-9 Pa.
- Also performed five-step startup checks at the baseline spatial resolutions
  (256 flame cells and 400 detonation cells). These exposed small negative
  species values between support nodes; output diagnostics retain them.
  These checks do not establish full-run accuracy or positivity everywhere.
- Independent constant-volume reference: relative density drift 0, relative
  energy drift 3.94e-11 over its 200-microsecond reference interval.
- Prepared ZND reference: D=2266.49206649 m/s, DCJ=1970.86266651 m/s,
  induction length 5.91699887e-5 m. Relative mass/momentum/stagnation-enthalpy
  flux spreads: 2.76e-16, 8.42e-11, 6.07e-10.
- Full flame initialization was generated successfully at 350 K, phi=.4,
  with unmodified LiDryer thermochemistry. Its Cantera flame speed is an
  initialization property, not the compressible verification target.
- **No full DG simulation was run. PeleC was not built or executed here.** Its
  pinned build script, planar input generator and extractor are supplied for
  the user; a separate `pelec.py smoke` command checks five reference steps.
  The extractor's unit conversion was unit-tested with a synthetic dataset,
  not with a real PeleC plotfile.

Final paired smoke outputs:

- `verification/results/reference_smoke_20261028_144725_373237` (4 ranks)
- `verification/results/reference_smoke_20261028_145120_974953` (1 rank)
- MPI differences are saved in the second directory's `mpi_comparison.json`.

Smoke status is execution success only. There is deliberately no blanket
"solver validated" flag in this suite.

## Projection options, 31 October 2026

- Added optional `nodal` mapping; `l2` remains the default. The main case-file
  executable and both reference-suite drivers expose the choice. Evolution
  mass, WENO/source projections, Cantera properties and species correction
  are unchanged. The mass-matrix test target needed its missing `Limiter.cc`
  dependency added to link the already-enabled Ihme limiter sources.
- Nine Python driver/report tests passed. The report distinguishes projection
  errors before species correction from changes introduced by correction.
- The generic `reactive_euler_1d` executable built successfully and completed
  a one-step four-rank case-file check with `projection nodal` and LSERK2.
- `mass_matrix_smoke_1` and `mass_matrix_smoke_4` passed for degrees 0 through 8:
  prescribed nodal thermodynamics, conservative L2 cell averages, one-sided
  shock traces, projection independent of evolution mass, and existing
  mass-inverted source balance. Projection does not silently clip species.
- For p=0 and p=2, both projections completed five steps of each of ignition,
  flame and detonation on one and four ranks (256 cells). All four matched
  pairs passed `check_mpi.py`; no retries occurred. These are execution and
  partition-equivalence checks, not long-time accuracy validation.
- A separate p=0, 1024-cell flame projection-only check gave maximum pressure
  errors of 6.49951548 Pa (L2) and 8.73231329e-7 Pa (nodal). Relative changes
  in the integrated initial mass and energy from L2 to nodal were
  -1.41029e-7 and -1.33018e-7 respectively (energy normalized by |E_L2|).
- Nodal accuracy is not pointwise accuracy everywhere: in the p=2, 256-cell
  flame the initial node pressure error was 7.61e-7 Pa, but the dense-sample
  projection error was 17.36 Pa. After five steps, eight dense samples had
  inadmissible negative trace-species values (minimum Y=-2.39e-8); the L2
  case also had this existing between-node issue (four samples, -4.33e-9).
  Neither option guarantees positivity or constant pressure between nodes.
- Artifacts: `verification/results/projection_checks_20261031/checks.json`,
  per-run logs/CSV samples, `mpi_comparison.json`, and
  `initial_inventory_comparison.json`. No full simulation or PeleC run was
  executed for this change.
