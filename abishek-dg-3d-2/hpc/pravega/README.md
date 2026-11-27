# PARAM Pravega support

The user executes all remote commands; the assistant does not access the server.

- `smoke/`: four fixed-step, ten-step, 8-cubed Q1 compatibility checks.
- `calibration/`: five adaptive, ten-step, 16-cubed Q3 checks (64-cubed scalar DOFs).
- `rank_sweep/`: the same cases with 12/24/48/96 active ranks inside one 96-core
  allocation; explicit host placement, core pinning, and a standard-library summary.
- `scaling_suite/`: p=1/2/3 at target 64/128/256 DOFs per axis, higher rank ranges,
  normal-endpoint bounded checks, staged submission, and separate production jobs.
- `validation/job449919.json`: parsed user-provided successful two-node smoke
  output, conserved/elemental inventory audit, and local Cantera 3.2 comparison.
- `validation/job449931.json`: successful adaptive calibration, timestep limits,
  warm cycle costs and explicitly labeled initial-rate extrapolations.

The site jobscript dependency prefix is copied on the server from the user's
working reacting-1d template; CPU jobs use Intel MPI with 48 ranks per node.
No production horizon is run by preparing these files. An intentional step-cap
stop is distinguished from a complete TGV trajectory in the calibration README.
