# Setup verification, 27 October 2026

No production benchmark evolution or full Cantera flame solve was run.

- Release build of `reactive_ihme_benchmark`: passed (deal.II 9.7.1,
  Cantera C++ 3.2.0, `build-cantera`).
- Direct Cantera property/source/transport tests, including the new
  prescribed-pressure outlet entropy, pressure and supersonic-outflow checks:
  passed.
- Westbrook mechanism: 9 species, 34 one-way reactions, 17 explicit reverse
  pairs; generated YAML loads successfully.
- Five accepted IMEX chemistry-implicit steps on one and four MPI ranks for
  both cases, with zero retries: completed.
- One/four-rank final-field equivalence: maximum scaled difference
  **8.948e-12** (synthetic premixed case) and **2.591e-15** (detonation).
- Additional degree-3, 40-cell, four-rank detonation check using the real
  algebraic reference and adaptive timestep path: exactly five tiny accepted
  steps, no retries.
- Algebraic equilibrium CJ solution: **1616.966690 m/s**; frozen shock
  **174720.989 Pa**, **1902.04855 K**; scaled RH residual **4.81e-15**.
  These are current-data reference values, not a reproduction of Table 5.

The shock smokes expose between-support-point negative trace species in the
dense diagnostic sampling. With the synthetic prescribed-speed shock at p=2,
the final raw minimum Y is approximately **-2.96e-10** (five invalid samples).
With the actual algebraic-CJ shock at p=3, it is **-5.94e-11** (four samples).
The stage correction accepts its own support points; it does not guarantee
nonnegativity at every point in the polynomial. This observation is recorded,
not repaired or hidden by the new driver. The completed runs establish that
the harness executes and MPI agrees, **not that the shock solution is validated**.
The broad synthetic premixed smoke has no invalid dense diagnostic samples.

Final fixed-step smoke results:

- `verification/results/ihme_smoke_20261027_175216_623859` (one rank)
- `verification/results/ihme_smoke_20261027_175228_942717` (four ranks)

Additional degree-3 adaptive five-step check:

- `verification/results/ihme_pilot_20261027_175303_126763`

Re-run the rank comparison without any simulation:

```bash
python3 verification/ihme/check_smokes.py \
  verification/results/ihme_smoke_20261027_175216_623859 \
  verification/results/ihme_smoke_20261027_175228_942717
```
