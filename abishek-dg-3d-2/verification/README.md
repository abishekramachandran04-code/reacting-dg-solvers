# Verification workflows

Run from the solver root. Python tools require the packages in requirements.txt; the C++ solver
does not require Python. See ../docs/Verification.md for the complete check descriptions.

```bash
python3 reference_suite/prepare.py # when invoked from verification/
```

From the solver root, the equivalent preparation command is:

```bash
python3 verification/reference_suite/prepare.py
python3 verification/reference_suite/run.py cases/smoke.prm --ranks 4 --output results/my_smoke
python3 verification/reference_suite/analyze.py results/my_smoke
python3 verification/timestepping/run.py cases/uniform_reactor.prm --dt 1e-9 --output results/time_study
python3 verification/timestepping/analyze.py results/time_study
python3 verification/regimes/run.py --cases smoke --degrees 0,1 --output results/method_checks
python3 verification/regimes/report.py results/method_checks
```

The driver records binary/input hashes, logs, status and outputs in distinct directories. Existing
nonempty output directories are rejected by the orchestration tools. The source numerical
configuration is fixed; these tools select cases, polynomial degree and the four supported methods.
