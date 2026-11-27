# Six 1D time-integration benchmarks

From WSL, in the MPI project:

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
cmake --build build-cantera --target reactive_reference_benchmark -j2
bash verification/regimes/run.sh --mode pilot --output verification/results/regimes_pilot_tight_bdf --resume
```

The pilot exercises all eight methods at p=2 on the coarser mesh. It uses short physical intervals (2 ns for spatial cases and 20 ns for homogeneous cases). It checks execution and timing. Ignition delay and long-time behavior require the full intervals. The frozen premixed-flame reference has snapshots only at 0 and 10 microseconds.

Inspect the full campaign before launching it:

```bash
bash verification/regimes/run.sh --mode full --plan
bash verification/regimes/run.sh --mode full --output verification/results/regimes_full_tight_bdf --resume
```

With the retained tighter BDF tolerances, there are **1,020 DG integrations plus four PeleC integrations** in a new default full campaign. This removes the former 84 extra BDF tolerance-comparison runs. Use a fresh output directory for this updated matrix. For a smaller independent batch, use e.g.

```bash
bash verification/regimes/run.sh --mode full --cases diffusion --degrees 2 \
  --output verification/results/regimes_diffusion_p2 --resume
```

The output defaults to `verification/results/regimes_MODE`. Repeat an interrupted command with the same options and `--resume`. The driver verifies its configuration, inputs, binary and completed files. It restarts incomplete integrations from t=0 in fresh attempt directories. Use separate output folders for different selections. The driver uses four ranks for spatial runs and one for homogeneous runs. It uses the project's existing Python 3 environment. Set `COMBUSTION_PYTHON` to override it.

The six physical benchmark families each run eight time integrators. Use these commands for independent full campaigns, each with its own output and resume state:

```bash
bash verification/regimes/run.sh --mode full --cases ignition  --output verification/results/full_ignition_tight_bdf  --resume
bash verification/regimes/run.sh --mode full --cases flame     --output verification/results/full_flame_tight_bdf     --resume
bash verification/regimes/run.sh --mode full --cases advection --output verification/results/full_advection_tight_bdf --resume
bash verification/regimes/run.sh --mode full --cases diffusion --output verification/results/full_diffusion_tight_bdf --resume
bash verification/regimes/run.sh --mode full --cases sweep     --output verification/results/full_sweep_tight_bdf     --resume
bash verification/regimes/run.sh --mode full --cases hotspot   --output verification/results/full_hotspot_tight_bdf   --resume
```

| Family | Full DG meshes | Physics, interval and independent reference |
|---|---|---|
| ignition | 4, 8 | Existing homogeneous 1100 K stoichiometric H2/air, 1 atm, 200 µs. Frozen tight constant-volume Cantera history. |
| flame | 256, 512 | Existing 350 K lean flame, prescribed reservoirs, 10 µs. Frozen 1024-cell PeleC reference. |
| advection | 16, 32 | One periodic entropy wave in 2 mm at 180 m/s. Uniform pressure, composition and velocity. A sinusoidal density variation of 10% translates exactly for one period. |
| diffusion | 32, 64 | Periodic 100 µm interval. H2/N2 at 850 ± 60 K with a composition perturbation, two wavelengths, chemistry disabled, full transport for 0.1 µs. Refined PeleC. Also an isolated analytic species decay on the same meshes for 0.4 µs. |
| sweep | 4, 8 | Four homogeneous H2/air reactors at 1150 and 1300 K, each at 1 and 3 atm. Each end time is 1.8 times the Cantera time to a 400 K rise. Tight constant-volume Cantera history for each initial condition. |
| hotspot | 32, 64 | Periodic 1 mm stoichiometric H2/air, 1 atm, initially at rest. Smooth localized peak at 1600 K in a 1050 K background, 8 µs, full transport and chemistry. Refined PeleC. |

All six families use HLLC with LF fallback, full mass, nodal conservative projection, quadrature-aware Aswin correction, fluid GLL and p+1 chemistry Gauss points. Viscous cases use BR2. Smooth benchmarks run with WENO off. The analytic diffusion subcase creates two thermodynamically and mechanically identical copies of LiDryer N2, `N2A` and `N2B`. At constant 800 K, 1 atm and zero velocity, the binary diffusivity D is constant. The exact mass fraction is `0.5 + 0.1 sin(k x) exp(-D k² t)`, with k = 2π/L. This exercises the normal variable-mixture transport implementation in a limit with a known solution. All physical mixtures use the original LiDryer mechanism.

## Temporal comparison

The default full matrix covers p=1,2,3 and adaptive CFL factors 1 and 0.5. A factor scales the advection, diffusion and explicit chemistry limits together, including explicit chemistry substeps. All BDF runs use rtol=1e-10 and atol=1e-15 at both timestep settings. The family counts are ignition 96, flame 108, advection 108, diffusion 216, sweep 384 and hotspot 108. Strang methods remain second order. Use `--cases`, `--schemes`, `--degrees` and `--scales` to select a subset. Requested schemes can coincide when an operator vanishes.

Each spatial discretization gets two unsplit SSPRK3 reference runs with factors 0.25 and 0.125 by default. Compare their field difference with the candidate-to-fine-reference error before ranking methods. If these are comparable, that field's temporal error is unresolved. Homogeneous ignition instead has the reference reactor trajectory, since the uniform conservative state is exactly representable on every mesh. Explicit chemistry is stiff near ignition, so these full runs can be expensive. Exact wave and tracer errors include spatial projection and discretization error.

## PeleC and output

The default `--phase all` prepares references, runs DG and analyzes the fields. For diffusion and the hot spot it reuses the installed pinned PMF executable from `~/pelec-reference/build.json` (`--pelec-build PATH` to override). It generates its own periodic PMF inputs. Full runs use 128 and 256 longitudinal cells and 4×4 transverse cells, with a refined timestep. Both grids export initial, quarter, half, three-quarter and final profiles. Initial temperature, composition, pressure and velocity are checked against the input. The installed PeleC uses fitted transport coefficients and bulk viscosity. DG uses direct Cantera transport and Stokes stress. Residual inter-code differences include those model differences. `pelec_refinement.json` records coarse-to-fine changes, not exact continuum errors.

PeleC crashes, unavailable builds and invalid reference files are recorded in `reference_runs.json` and `reference_unavailable.json`. The remaining reference jobs and DG integrations continue. Analysis uses verified reference files when available and labels other external comparisons unavailable. Same-mesh DG temporal comparisons and analytic/Cantera comparisons still run.

An individual DG failure is saved in `runs.json`, and the campaign immediately advances to the next queued run. Each run gets one campaign attempt plus the solver's existing timestep retries. After all runs have been attempted, the driver writes `campaign_status.json` with completed/failed counts and analysis/reference failures. It exits normally after processing the queue so a shell script can proceed to another family. Check `all_succeeded` in that file for the outcome. Repeat the same command with `--resume` to retry failed runs and references while retaining completed DG results.

To assess the updated BDF history handling, run only the two BDF schemes in a fresh ignition campaign (24 runs):

```bash
cmake --build build-cantera --target reactive_reference_benchmark -j2
bash verification/regimes/run.sh --mode full --cases ignition \
  --schemes strang_ssprk3_bdf,strang_imex_bdf \
  --output verification/results/ignition_bdf_history --resume
```

The BDF tolerances remain rtol=1e-10 and atol=1e-15. New `BDF_restart` and
`BDF_continue` progress counters show when history was reset or retained;
`solver_steps.csv` also records `bdf_last_order`.

`--phase references` runs only input/reference preparation. `--phase dg` runs DG and records when independent references are unavailable. Use the same options and output with `--resume --phase all` to complete both. For smooth periodic cases, domain inventory changes measure conservation. The premixed flame has mass and energy fluxes through its reservoirs.

On WSL the pinned PeleC can exit with signal 11 in its tabulated-function factory destructor after writing its end-of-run report. The driver checks the stack against the executable and reads all five plotfiles, verifying the times, grid, finite fields, species closure and initial profile. A recovered reference records the original attempt, log checksum and `factory_shutdown_fault` in `reference.json`. To perform only this postprocessing on an interrupted campaign, use `--resume --phase recover`.

Read `summary.csv` for wall time, accepted steps, errors and conservation. `metrics.json` has per-field errors, sampled reactor-history comparisons, elemental balances and detailed timing. Individual runs save histories, timestep and solver-work diagnostics and full conservative polynomial samples. Analysis reconstructs 129 points per cell including both traces. The PeleC profile comparisons use interpolated FV data, and the two reference resolutions indicate sensitivity to this comparison. `unavailable.json` lists failed or unanalyzed runs. Passing a smoke verifies execution only.

Re-analyze an existing campaign or generate individual two-line profile PNGs (one DG run and its time-matched reference):

```bash
bash verification/regimes/run.sh --phase analyze --output verification/results/regimes_full
'/mnt/e/DGFEM Combustion/.venv-adg/bin/python3' verification/regimes/report.py \
  verification/results/regimes_full --plot-run advection_N32_p3_lserk2_1_default_candidate
```
