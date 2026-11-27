#!/usr/bin/env python3
"""Short serial/MPI equivalence checks; no production simulations or pip needed."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(command, env, log):
    result = subprocess.run(command, cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=90)
    log.write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed; see {log}\n{result.stdout[-3000:]}")


def compare(first, second):
    with first.open() as stream:
        reference = list(csv.DictReader(stream))
    with second.open() as stream:
        actual = list(csv.DictReader(stream))
    if len(reference) != len(actual):
        raise RuntimeError("Output row count differs")
    scaled = temperature = species = 0.0
    for a, b in zip(reference, actual):
        if a.keys() != b.keys():
            raise RuntimeError("Output columns differ")
        for key in a:
            x, y = float(a[key]), float(b[key])
            if not math.isfinite(x) or not math.isfinite(y):
                raise RuntimeError("Nonfinite output")
            error = abs(x-y)
            scaled = max(scaled, error/max(1.0, abs(x)))
            if key == "T":
                temperature = max(temperature, error)
            if key.startswith("Y"):
                species = max(species, error)
    if scaled > 2e-8:
        raise RuntimeError(f"Serial/MPI scaled difference {scaled:.3e} exceeds 2e-8")
    return {"max_scaled_difference": scaled, "max_T_difference_K": temperature,
            "max_Y_difference": species}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", default="1,2,4")
    parser.add_argument("--build", type=Path, default=ROOT/"build")
    parser.add_argument("--serial-executable", type=Path)
    parser.add_argument("--corrections", default="conservative")
    parser.add_argument("--mass-matrix", choices=("exact", "lobatto"), default="exact")
    parser.add_argument("--implicit-split", choices=("chemistry", "coupled"), default="chemistry")
    parser.add_argument("--time-integrator", choices=("imex", "lserk2", "lserk3", "lserk4"), default="imex")
    parser.add_argument("--cases", help="Optional comma-separated case names, e.g. lf_sipg")
    args = parser.parse_args()
    ranks = [int(x) for x in args.ranks.split(",")]
    if not ranks or min(ranks) < 1 or max(ranks) > 4:
        parser.error("Smoke ranks must be between 1 and 4")
    build = args.build.resolve()
    serial, parallel = build/"reactive_serial_reference", build/"reactive_euler_1d"
    if args.serial_executable:
        serial = args.serial_executable.resolve()
    corrections = args.corrections.split(",")
    if any(c not in ("aswin", "conservative", "species") for c in corrections):
        parser.error("Unknown correction mode")
    if not serial.is_file() or not parallel.is_file():
        parser.error("Build reactive_serial_reference and reactive_euler_1d first")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", DEAL_II_NUM_THREADS="1")
    output = ROOT/"verification/results/mpi_smoke"
    output.mkdir(parents=True, exist_ok=True)
    # Nine cells tests uneven partitions. Four cells tests one owned cell/rank.
    cases = [(f"{flux}_{method}", flux, method, 1, 9,
              "periodic" if flux == "lf" else "characteristic", 0)
             for flux in ("lf", "hllc") for method in ("sipg", "br2")]
    cases += [("weno_p3_periodic", "lf", "none", 3, 9, "periodic", 1),
              ("weno_p3_characteristic", "hllc", "none", 3, 9, "characteristic", 1),
              ("one_cell_per_rank", "hllc_lm", "br2", 2, 4, "periodic", 0)]
    if args.cases:
        requested = set(args.cases.split(","))
        if not requested.issubset({case[0] for case in cases}):
            parser.error("Unknown smoke case")
        cases = [case for case in cases if case[0] in requested]
    reports = []
    for correction, name, flux, method, degree, cells, boundary, limiter in (
            (c, *case) for c in corrections for case in cases):
        name = correction + "_" + name
        case_dir = Path(tempfile.mkdtemp(prefix=name+"_", dir=output))
        # A small reacting jump at a rank interface exercises halo fluxes and
        # off-rank diffusion. All species start positive for Newton probing.
        duration = "2e-10" if args.time_integrator == "imex" else "1e-12"
        text = f"""mechanism {os.path.relpath(ROOT / 'cases/h2o2.mech', case_dir)}
transport {os.path.relpath(ROOT / 'cases/h2o2.transport', case_dir)}
cells {cells}
degree {degree}
x_left 0
x_right 0.01
interface {0.006666666666666667 if limiter else 0.0033333333333333335}
final_time {duration}
cfl 0.15
max_steps 3
output_every 1
boundary {boundary}
flux {flux}
correction {correction}
mass_matrix {args.mass_matrix}
implicit_split {args.implicit_split}
time_integrator {args.time_integrator}
viscous {method}
transport_boundary inlet_outlet
limiter {limiter}
jump_threshold {0.00001 if limiter else 0.08}
left 0.20 1 1500 0.02 0.001 0.001 0.21 0.001 0.01 0.001 0.001 0.001 0.754
right 0.201 1 1490 0.019 0.001 0.001 0.211 0.001 0.01 0.001 0.001 0.001 0.754
"""
        def case(label):
            path = case_dir/f"{label}.prm"
            path.write_text(text+f"output_prefix {label}/flow\n")
            return path
        run([str(serial), str(case("serial"))], env, case_dir/"serial.log")
        for count in ranks:
            label = f"mpi{count}"
            run(["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(count),
                 str(parallel), str(case(label))], env, case_dir/f"{label}.log")
            first = sorted((case_dir/"serial").glob("flow_*.csv"))
            second = sorted((case_dir/label).glob("flow_*.csv"))
            if len(first) != len(second):
                raise RuntimeError("Accepted timestep/output counts differ")
            metrics = [compare(a, b) for a, b in zip(first, second)]
            row = {"case": name, "mass_matrix": args.mass_matrix, "implicit_split": args.implicit_split,
                   "time_integrator": args.time_integrator, "ranks": count, "steps": len(first)-1,
                   **{key: max(m[key] for m in metrics) for key in metrics[0]}}
            reports.append(row)
            print(f"PASS {name} ranks={count} steps={row['steps']} "
                  f"scaled={row['max_scaled_difference']:.3e} "
                  f"T_K={row['max_T_difference_K']:.3e}", flush=True)
    report = output/"latest.json"
    report.write_text(json.dumps(reports, indent=2)+"\n")
    print(f"{len(reports)} short comparisons passed. Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
