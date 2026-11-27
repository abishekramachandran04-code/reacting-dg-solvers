# Active-rank sweep within one 96-core allocation

Use the working two-node, 48-tasks-per-node debug dependency prefix. The suffix
`job_body.sh` runs 12, 24, 48 and 96 **active** ranks sequentially for each of the
five calibration cases. All PRMs are byte-identical to the preceding calibration:
16-cubed Q3 elements, 64-cubed scalar DOFs, SSPRK3, Cantera, conservative gradients,
fluid Gauss 6 and chemistry Gauss 4 per direction, ten accepted steps maximum and
zero retries. No numerical solver source is changed.

12/24/48 ranks run on the first allocated node. 96 ranks use both nodes with
48 processes per node. The Slurm reservation stays at 96 cores throughout;
this measures single-case latency and does not reduce the reserved core charge.
All OMP/BLAS/deal.II thread counts are one. Physical-core domains use scatter
ordering and respect Slurm CPU masks. Intel MPI startup mapping/pinning is saved
in each `run.log` with `I_MPI_DEBUG=4`.

`I_MPI_JOB_RESPECT_PROCESS_PLACEMENT=off` permits our explicit `-ppn` and host
selection rather than inheriting Slurm's 48-processes-per-node placement. These
controls are documented in the [Intel MPI 2019 reference](https://cdrdv2-public.intel.com/671505/intelmpi-2019u1-developer-reference-linux.pdf)
and [scheduler guide](https://www.intel.com/content/www/us/en/docs/mpi-library/developer-guide-linux/2021-18/job-schedulers-support.html).
The override changes process placement inside allocated nodes; CPU-mask respect
remains enabled. Lower-rank runs intentionally leave allocated cores unused.

The t*=20 horizon remains in each PRM so adaptive CFL limits are exercised
normally. An exit code 1 is accepted only for the intentional ten-step cap,
with steps=10, rejected_steps=0 and the requested active MPI count. Other failures
are reported. All 20 trajectories remain bounded by ten steps each.

`summarize.py` needs only Python 3.6+ and the standard library. It validates the
step counts and adaptive histories, compares final nonzero observables across
ranks, and writes JSON/CSV tables. Warm times exclude initialization and the first
two steps. The full step-cycle statistic includes adaptive preparation and the
history-every-step diagnostic cost; RK timing is reported separately. Startup
mapping records are checked for host distribution and overlapping CPU masks
when their format is recognized. An unknown format is explicitly marked
unverified and should be inspected in `run.log`.

This is one short sample per configuration. It does not establish turbulent-phase
cost, long-time stability or statistically significant timing differences.
