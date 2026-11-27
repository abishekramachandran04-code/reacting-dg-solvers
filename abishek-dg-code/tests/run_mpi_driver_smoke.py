#!/usr/bin/env python3
"""Tiny one-rank/four-rank checks of global benchmark and flame diagnostics."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile
from run_mpi_smoke import ROOT, run, compare


def history(first, second):
    with first.open() as stream:
        a = list(csv.DictReader(stream))
    with second.open() as stream:
        b = list(csv.DictReader(stream))
    if len(a) != len(b):
        raise RuntimeError("History lengths differ")
    error = 0.0
    for x, y in zip(a, b):
        for key in x:
            if key == "wall_seconds":
                continue
            v, w = float(x[key]), float(y[key])
            if math.isnan(v) and math.isnan(w):
                continue  # An ignition/shock front can be absent in a tiny smoke.
            if not math.isfinite(v) or not math.isfinite(w):
                raise RuntimeError(f"Nonfinite history column {key}")
            error = max(error, abs(v-w)/max(1.0, abs(v)))
    if error > 2e-8:
        raise RuntimeError(f"Global history difference {error:.3e}")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=ROOT.parent/"verification/results/flame_reference.csv")
    parser.add_argument("--shock-state", type=Path,
                        default=ROOT.parent/"verification/results/adg/initial_states/cj_0a084674f5cfdfed.txt")
    args = parser.parse_args()
    output = ROOT/"verification/results/mpi_driver_smoke"
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=output))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", DEAL_II_NUM_THREADS="1")
    def mpi(ranks, executable, arguments, label):
        log = directory/f"{label}_{ranks}.log"
        run(["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(ranks),
             str(ROOT/"build"/executable), *map(str, arguments)], env, log)
        return log
    reports = []
    for name in ("autoignition", "detonation"):
        if name == "detonation" and not args.shock_state.is_file():
            print("SKIP detonation driver: no precomputed shock state")
            continue
        paths = []
        for ranks in (1, 4):
            path = directory/f"{name}_{ranks}"
            arguments = ["--case", name, "--mechanism", ROOT/"cases/h2o2.mech",
                         "--transport", ROOT/"cases/h2o2.transport", "--cells", 8,
                         "--degree", 1, "--final-time", 1e-12, "--cfl", .15,
                         "--output-dt", 1e-12, "--profile-points", 32,
                         "--max-steps", 8, "--limiter", 0, "--output", path]
            if name == "detonation":
                arguments += ["--shock-state", args.shock_state]
            mpi(ranks, "reactive_adg_benchmark", arguments, name)
            paths.append(path)
        error = history(paths[0]/"history.csv", paths[1]/"history.csv")
        for first in sorted(paths[0].glob("profile_*.csv")):
            error = max(error, compare(first, paths[1]/first.name)["max_scaled_difference"])
        reports.append({"driver": name, "max_scaled_difference": error})
        print(f"PASS {name} driver ranks=1,4 scaled={error:.3e}", flush=True)
    if args.reference.is_file():
        for name in ("resolved", "evolved"):
            logs, profiles = [], []
            for ranks in (1, 4):
                arguments = [ROOT/"cases/h2o2.mech", ROOT/"cases/h2o2.transport", args.reference,
                             "sipg"]
                if name == "resolved":
                    arguments += [16, 1, 0]  # Projection/residual only; no evolution.
                else:
                    profile = directory/f"flame_{ranks}.csv"
                    arguments += ["hllc", 16, 2, .0205, .0225, 1e-12, 1, profile, 0]
                    profiles.append(profile)
                logs.append(mpi(ranks, "reactive_flame_"+name, arguments, name))
            def metrics(path):
                values = {}
                for token in path.read_text().split():
                    if "=" not in token:
                        continue
                    key, value = token.split("=", 1)
                    try:
                        values[key] = float(value)
                    except ValueError:
                        pass
                return values
            a, b = map(metrics, logs)
            error = max(abs(a[key]-b[key])/max(1.0, abs(a[key])) for key in a)
            if error > 2e-8:
                raise RuntimeError(f"Flame {name} metric difference {error:.3e}")
            if profiles:
                error = max(error, compare(*profiles)["max_scaled_difference"])
            reports.append({"driver": "flame_"+name, "max_scaled_difference": error})
            print(f"PASS flame_{name} driver ranks=1,4 scaled={error:.3e}", flush=True)
    else:
        print("SKIP flame drivers: no precomputed flame reference")
    (output/"latest.json").write_text(json.dumps(reports, indent=2)+"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
