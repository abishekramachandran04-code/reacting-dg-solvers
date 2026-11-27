# Nonreacting 32 cubed elements, p=3

Two separate user-submitted production jobs target t*=20 with SSPRK3, full mass,
six-point Gauss fluid overintegration, BR2 and direct Cantera. Each has 128 cubed
scalar DOFs. No reacting configuration is changed.

* Low-Mach LF retains the original 300--5000 K O2/N2 model, Aswin (inactive in
  the completed baseline), CFL 0.8 and BR2 eta 2.
* Compressible HLLC uses conservative Ching positivity, CFL 0.15, BR2 eta 4 and
  NASA7 O2/N2 thermodynamics valid from 200 to 6000 K. Species transport data
  are copied from the original air model. Reference scales are recalculated
  at 350 K and 1 atm to retain Mach 0.5 and Re=1600.

The broader-temperature coefficients come from Cantera's `nasa_gas.yaml`,
not from extending the stated validity range of the old polynomial fits:
https://github.com/Cantera/cantera/blob/main/data/nasa_gas.yaml
`campaign_manifest.json` pins hashes, properties and source provenance. The
compressible model change is an adaptation; reference curves are comparisons
with a different material model, as documented by the original reference suite.

The existing Aswin algorithm and reacting Li-Dryer mechanism are unchanged.
Ching retains the current RK/BR2 stages. Its positivity component does not
implement entropy bounding or reproduce the complete paper's scheme/theorem.

## User commands on Pravega

From the solver root, prepare then submit:

```bash
python3 hpc/pravega/tgv128/campaign.py prepare
python3 hpc/pravega/tgv128/campaign.py submit
```

Defaults are 1536 ranks, 32 nodes, medium, eight hours. Existing site dependency
setup and MPI pinning are retained. Preparation never submits; submission skips
recorded job IDs. Use the printed IDs for squeue/sacct. Each independent job's
console is in `prepared/jobs/CASE/console-JOBID.out`; its result folder is
`results/pravega_production_JOBID/d128_p3_CASE`.

Each job first runs a one-step probe and a fresh eight-initial-step timing
window with at most ten steps and zero retries. Pinning, normal completion and
startup time bounds must pass. If the initial-rate extrapolation exceeds 70%
of the walltime allocation, production is not started. Production then starts
again from the original initial condition. This check cannot guarantee later
stability or runtime. No checkpoint/restart exists; the eight-hour request
provides substantial margin over the earlier nonreacting measurements.

The user's existing `.venv-plots/bin/python` is used as a fallback for automatic
postprocessing if the launcher's Python lacks plotting dependencies. A plotting
problem is recorded in `plot_status.json` and `plot_postprocess.log`; it does not
discard completed solver histories.

## Local validation

`prepare_nonreacting_128.py` generates the assets without running a solver.
`reactive_3d_tests cases/LiDryer.yaml archived_nonreacting_cell` replays the
archived cell from job 449970. It requires Aswin to reproduce the original
failure and the actual Ching implementation to repair all check points while
preserving component means. It also checks the broader-air variant.
`smoke_nonreacting_128.py` is explicitly bounded: per case, one probe plus
at most ten adaptive steps on only 8 cubed Q3 elements.
