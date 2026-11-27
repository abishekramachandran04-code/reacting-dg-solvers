# Aswin / current p=0 DG / saved PeleC flame comparison

This driver runs **Aswin only** on the shared 3-cm LiDryer flame profile, then
compares at 10 microseconds with the saved 1024-cell PeleC run and our completed
1024-cell p=0 nodal-projection run. Aswin uses **p=1, 1024 global cells, four
MPI ranks, native RK2 and a fixed 1-ns timestep** (about 10,000 steps).
The original source supports p=1--3. The comparison adapter additionally
supports p=0 using a constant basis with one midpoint node.

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source '/mnt/e/DGFEM Combustion/.venv-adg/bin/activate'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1

python3 verification/reference_suite/aswin.py build --jobs 2
python3 -u verification/reference_suite/aswin.py run \
  --mode baseline --degree 1 --cells 1024 --ranks 4 --dt 1e-9
```

For exactly five timesteps, replace `--mode baseline` by `--mode smoke`.
Smoke output is explicitly excluded from the 10-microsecond reference comparison.
The original program prints every timestep. A full run produces a timestamped
`verification/results/aswin_pelec_baseline_*` directory containing:

- `comparison.png`: T, p, u and OH against our saved run and PeleC.
- `pressure_projection.png`: initial versus final pressure, showing both
  reconstructed cell centers and the original Aswin support nodes.
- `summary.json` and `REPORT.md`: errors, timing and comparison limitations.
- `aswin/soln/nodes_*.csv`: separate conservative coefficients at every DG node;
  two traces at a shared face are retained, not averaged.
- `initial_centers.csv` and `final_centers.csv`: conservative-polynomial
  evaluation followed by EOS recovery at matching FV cell centers.

The report separates flat pressure at support nodes from pressure between
nodes. For p=1, the center conservative state is also the exact cell average,
but its EOS pressure need not equal the average of the nodal pressures.
This is why both initial and final reconstructed pressures are saved.

## What is adapted

The build generates a separate source file under `build-aswin-pelec/adapter`.
It does **not** edit the original `aswin-dg-code` source or our solver.
The problem-data loader, snapshot writer and stdout precision are adapted.
For p=0 support the generated copy also replaces the otherwise invalid
one-point Lobatto rules with midpoint Gauss rules, adds reference mass inverse
1/2, derivative 0 and weight 2, and computes cell width from the mesh rather
than two endpoint nodes. Higher-degree branches retain their existing rules.
Unchanged numerical methods and methods extended for p=0 are recorded
separately in `build-aswin-pelec/adapter.json`.

The new loader samples the existing input profile at Aswin's GLL nodes using
the same mole-fraction interpolation and Cantera EOS as the current reference
suite. It sets rhoE = rho(e + u^2/2) and retains the supplied lab-frame velocity;
the original Aswin problem-specific velocity shift and energy construction
are not used. Its stage correction, LF flux, auxiliary-gradient viscous flux,
RK coefficients and time loop remain the supplied implementation. The p=0
basis changes apply in the volume/gradient and communication setup as needed.

Aswin's strong inlet and pressure outlet are retained, with boundary states
from this profile. They differ from the prescribed exterior reservoirs in
our/PeleC run. Its mixture-averaged species flux also lacks our explicit
species mass-flux correction. PeleC uses fitted transport coefficients, whereas
Aswin and our code use direct Cantera coefficients. The comparison therefore
tests these implementations on shared physical input, not one isolated scheme.

## Matching p=0 and the completed run's 0.1-ns timestep

Both runs below use 1024 cells, four ranks, midpoint nodal projection,
LSERK2, fixed dt=1e-10 s and final time 1e-5 s (about 100,000 steps).
Run the commands sequentially in the same shell. The final comparison uses
the newly completed fixed-step DG run, rather than the old adaptive-step run.

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source '/mnt/e/DGFEM Combustion/.venv-adg/bin/activate'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
python3 verification/reference_suite/aswin.py build --jobs 2

OUT="verification/results/p0_same_dt_$(date +%Y%m%d_%H%M%S)"
python3 -u verification/reference_suite/run_p0.py \
  --case flame --mode baseline --ranks 4 --flame-cells 1024 \
  --projection nodal --integrator lserk2 \
  --fixed-dt 1e-10 --final-time 1e-5 --progress-every 1000 \
  --output "$OUT/ours"

python3 -u verification/reference_suite/aswin.py run \
  --mode baseline --degree 0 --cells 1024 --ranks 4 --dt 1e-10 \
  --ours "$OUT/ours/flame" --output "$OUT/aswin"
```

This is a p=0 extension of Aswin's implementation, not an originally supplied
and validated degree option. Its native central auxiliary-gradient/central
viscous flux is retained: at p=0 it forms a centered cell-gradient operator,
whose composition can leave an odd-even diffusion mode undamped. It is not
replaced by our two-point BR2 flux. Strong inlet/outlet application now sets
the first/last cell rather than one endpoint DOF. These differences remain
visible in the comparison and should be considered when interpreting it.

The p=0 extension passed six adapter/report checks, a five-step 1024-cell
flame smoke at dt=1e-10, and a five-step uniform inert-state test on four ranks.
The latter changed pressure by only 1.46e-11 Pa. The p=1 five-step output was
identical to the pre-extension output. Our fixed-step p=0 flame smoke also
completed five steps; its initial rho and rhoE match the Aswin p=0 input to
2.34e-15 kg/m^3 and 3.79e-10 J/m^3, respectively. Evidence is in
`verification/results/aswin_p0_checks_20261031_162144/checks.json`,
`aswin_pelec_smoke_20261031_162039_274899`, and
`p0_diagnostics_20261031_161816_449197`. No full run was performed for these checks.

## Saved references and checks

The default references are:

- PeleC: `reference_baseline_20261028_150903_718649/analysis_completed/pelec_recovered_profiles.npz`
- Our run: `p0_diagnostics_20261031_102601_852124/flame`

Both are under `verification/results`. The driver checks profile/mechanism
hashes, our run's degree, cell count and final time, and the saved PeleC artifact
hash. The saved PeleC final Header records 10 microseconds and 1024 cells.
PeleC wrote that final plotfile before a shutdown failure; a finer PeleC run
was not completed. The reference is therefore not refinement verified.

The timings are recorded, but different degrees, timesteps and output cadence
make this a physics comparison rather than a controlled speed test.

```bash
python3 verification/reference_suite/test_aswin.py
# Regenerate an existing report without running a simulation:
python3 verification/reference_suite/aswin.py analyze verification/results/aswin_pelec_baseline_TIMESTAMP
```

Handover checks (2026-10-31): six adapter/report tests passed. Two 1024-cell p=1
smokes completed exactly five 1-ns steps on four and two ranks. Their maximum
final nodal pressure difference was 2.91e-11 Pa; temperature difference was
4.55e-13 K. Original Aswin source hashes were unchanged. Results are in
`aswin_pelec_smoke_20261031_152342_269569` and
`aswin_pelec_smoke_20261031_152702_492099` under `verification/results`.
No full simulation was run during implementation.

The initial four-rank smoke had a 9.52e-5 Pa maximum nodal pressure error, but
its reconstructed cell-center pressure reached 101344.4696 Pa (19.4696 Pa
above ambient) before stepping. This is recorded as a projection effect,
not evidence of a time-evolution error or a full benchmark result.
