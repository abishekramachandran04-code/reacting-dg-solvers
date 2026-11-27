PARAM Pravega ten-step adaptive calibration

Five cases: low-Mach LF/HLLC, compressible nonreacting HLLC, reacting HLLC
with Aswin/Ching. All use 16^3 elements, Q3 (64^3 scalar DOFs), Cantera,
SSPRK3, fluid Gauss 6^3 and chemistry Gauss 4^3. Existing CFL/BR2 policies
are retained: low-Mach CFL .8 / eta 2; others CFL .15 / eta 4.

The normal t*=20 horizon is retained but max steps=10 and max retries=0.
An explicit max-step termination after ten accepted steps is EXPECTED.
Thus solver status completed=false and its exit code 1 are accepted only
when the exact max-step reason is present, steps=10 and rejected_steps=0.
Other failures are not accepted and make the Slurm job fail. All five
cases are attempted even when one numerical case fails.

No tiny fixed dt is imposed. Adaptive limits are evaluated normally, with
the normal dtmax*=.01 cap. This measures initial-state costs and limits;
it cannot establish turbulent-phase performance or long-time stability.

Prepend the original two-node/48-ranks-per-node debug dependency prefix,
excluding its for-ntrial loop, to job_body.sh. Submit with sbatch from
hpc/pravega/calibration. Results use unique job-ID directories.
