# Scaling at 64, 128 and 256 scalar DOFs per direction

This standard-library Python 3.6+ workflow prepares site-format Slurm scripts.
The user executes every server command. Preparing files never submits jobs;
`submit` is a separate explicit command. Numerical solver sources are unchanged.

## Configuration

The default includes p=1,2,3 and five variants: low-Mach LF/HLLC, compressible
nonreacting HLLC, reacting HLLC with Aswin/Ching. SSPRK3, direct Cantera,
conservative-chain-rule gradients, full mass and BR2 are retained. Fluid Gauss
counts are 3/4/6 for p=1/2/3, matching the existing performance-smoke policy;
chemistry stays p+1 per direction. CFL remains .8 for low-Mach and .15 for
compressible/reacting, with diffusion CFL .5 and BR2 eta 2/4 respectively.

| Target scalar DOFs/axis | p=1 elements/axis | p=2 elements/axis (actual DOFs) | p=3 elements/axis |
|---|---:|---:|---:|
| 64 | 32 | 21 (63) | 16 |
| 128 | 64 | 43 (129) | 32 |
| 256 | 128 | 85 (255) | 64 |

Each rank-count point gets its own allocation, with 48 ranks per node. Core
pinning uses the previously tested scatter policy and Slurm CPU-mask respect.
MPI startup maps are validated for all ranks, host counts and overlapping masks.

| Target DOFs/axis | Tested active ranks | Partitions |
|---|---|---|
| 64 | 96, 192, 384, 768 | small |
| 128 | 192, 384, 768, 1536 | small; medium for 1536 |
| 256 | 384, 768, 1536, 3072 | small; medium for 1536/3072 |

These counts follow the published [SERC queue policy](https://www.serc.iisc.ac.in/queues-on-param-pravega/).
The scripts retain the working dependency prefix from `calibration/jobscript`;
only job name, nodes, partition and walltime are replaced. Every allocation uses
all requested cores. The old 96-core-underfill experiment remains separate.

## Bounded normal-exit measurements

For each mesh/degree/variant, one single-step probe records the actual initial
adaptive limits. Its requested end time is 1e-12 convective units; dt=0 means the
normal advection, diffusion and chemistry estimators still run. The actual
measurement starts again from the original initial condition with a horizon of
eight initial accepted-step bounds. Its hard maximum is ten steps and retries
are zero. Usually eight or nine steps reach that horizon normally. If it needs
more than ten, or a stage fails, the check fails; no automatic retry/rerun occurs.
Thus each configuration uses at most eleven solver steps across two invocations.

Every accepted check must return MPI code 0 and completed=true. This avoids using
the earlier intentional max-step exception as a successful termination protocol.
Warm timing excludes initialization, the first two steps and the final shortened
step. Both RK time and full cycle time are reported; cycle time includes adaptive
preparation and history-every-step diagnostics. A single short sample cannot
establish turbulent-phase cost, production stability or statistical significance.

## Server commands

From the solver root:

```bash
python3 hpc/pravega/scaling_suite/workflow.py prepare --dofs 64 128 256 --degrees 1 2 3
python3 hpc/pravega/scaling_suite/workflow.py submit --dofs 64
```

This submits four jobs for the 64 target only, each containing all three degrees
and five variants. Submit 128 and 256 with the analogous commands after reviewing
the preceding stage. Stage-by-stage submission respects the smaller medium
queue's queued-job limit and makes failures visible before larger allocations.
Existing submission records are skipped. After a disconnected submission, check
the queue before retrying if no submission record was saved.

### One LF case in debug at 128 cubed DOFs

Debug permits 96--528 cores and at most one hour under the published policy.
The following prepares only the low-Mach LF case, with 32 cubed elements at
p=3, 528 ranks on eleven nodes, and a fifteen-minute allocation. It runs the
same bounded protocol: one probe step plus at most ten measured steps. It does
not run the full t*=20 trajectory or modify the solver's numerical methods.

```bash
python3 hpc/pravega/scaling_suite/workflow.py prepare \
  --output hpc/pravega/lf128_debug \
  --dofs 128 --degrees 3 --cases low_mach_lf --ranks 528 \
  --partition debug --walltime 00:15:00
python3 hpc/pravega/scaling_suite/workflow.py submit \
  --folder hpc/pravega/lf128_debug --dofs 128
```

After the debug job completes, collect that folder explicitly:

```bash
python3 hpc/pravega/scaling_suite/workflow.py collect \
  --folder hpc/pravega/lf128_debug
```

Use `--measurements hpc/pravega/lf128_debug/scaling_summary.json` when preparing
a production run at the measured 528 ranks. Prefer small with sufficient
walltime for the full t*=20 trajectory; a debug measurement does not establish
the fastest rank count at this mesh size. Additional small/medium measurements
can compare more ranks without changing the case. The original prepare command
still defaults to all five cases and its original rank plan.

Collect saved summaries with:

```bash
python3 hpc/pravega/scaling_suite/workflow.py collect
```

It writes `prepared/scaling_summary.json` and `.csv`, lists pending jobs, compares
final observables across rank counts, and reports the fastest measured count per
case. Initial-rate t*=20 extrapolations are labeled explicitly. Missing or failed
points remain visible. A minimum over tested points is not a proven global optimum.
Use a new `--output` folder for an expanded rank range or independent repetition.

## Production after reviewing scaling

The `production` command generates one full-run job for a selected case, degree,
mesh and measured rank count. It requires the collected measurement record;
it does not submit the generated job. An explicit partition/walltime can be
selected, including small72 when the ranks fit its limits. The default horizon
is t*=20. Completed production runs generate plots/reference overlays if NumPy
and Matplotlib are available; otherwise `plot_status.json` records that plotting
is pending and saved histories can be postprocessed on the laptop.

**Checkpoint/restart is not implemented.** Queue walltime expiry leaves an
incomplete trajectory. Initial-state timing estimates cannot guarantee that a
full reacting run fits its queue; resolve that before committing long jobs.
Histories, configuration and manifests are retained in job-ID result directories.
No production execution is part of the scaling commands above.
