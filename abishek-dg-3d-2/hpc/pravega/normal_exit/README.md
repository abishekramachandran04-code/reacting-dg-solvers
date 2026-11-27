# Normal endpoint check

One low-Mach LF run uses the existing 16-cubed Q3/64-cubed scalar-DOF parameters,
96 active ranks, the same core pinning, adaptive CFL and quadrature rules.
Only the final time changes: it is slightly below the sum of the ten adaptive
steps already measured in jobs 449931 and 449938. Thus the solver should reach
its requested final time on step ten and return zero normally. The hard step
limit remains ten and max retries remains zero. No solver source is changed.

This separates ordinary successful completion from the prior intentional
max-step exception, whose mpirun status was 255 on one otherwise complete
trajectory. The historical exit code is retained and its cause is not claimed
to be known. A nonzero launcher status remains a failure of this new check.

`make_job.sh` reuses the working calibration dependency prefix, requests two
nodes / 96 allocated cores in debug with five minutes walltime, and performs
only syntax/preparation checks. Submission is a separate user command.
