"""Run high-order flame projection and steady-residual refinement studies.

The C++ executable projects the *conservative* Cantera profile with a
reference-knot-aware quadrature and compares at the same physical points.
This script checks representation convergence, not flame-speed agreement.
"""
import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def integers(value: str) -> list[int]:
    answer = [int(part) for part in value.split(",")]
    if not answer or any(part < 1 for part in answer):
        raise argparse.ArgumentTypeError("expected positive comma-separated integers")
    return answer


def methods(value: str) -> list[str]:
    answer = value.split(",")
    if not answer or any(part not in ("sipg", "br2") for part in answer):
        raise argparse.ArgumentTypeError("methods must be sipg,br2, or both")
    return answer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpi-ranks", type=int, default=4)
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "verification/results/flame_reference.csv")
    parser.add_argument("--degrees", type=integers, default=[3, 4])
    parser.add_argument("--cells", type=integers, default=[128, 256, 512, 1024])
    parser.add_argument("--methods", type=methods, default=["sipg", "br2"])
    parser.add_argument("--rms-tolerance", type=float, default=10.0,
                        help="maximum temperature RMS error in K at the finest mesh and highest degree")
    parser.add_argument("--max-tolerance", type=float, default=50.0,
                        help="maximum pointwise temperature error in K at the finest mesh and highest degree")
    args = parser.parse_args()
    if args.mpi_ranks < 1 or min(args.cells) < args.mpi_ranks:
        parser.error("at least one global cell per MPI rank is required")
    args.reference = args.reference.resolve()
    if not args.reference.is_file():
        parser.error(f"reference missing: {args.reference}")
    if not math.isfinite(args.rms_tolerance) or args.rms_tolerance <= 0:
        parser.error("--rms-tolerance must be positive")
    if not math.isfinite(args.max_tolerance) or args.max_tolerance <= 0:
        parser.error("--max-tolerance must be positive")
    if len(set(args.cells)) != len(args.cells) or sorted(args.cells) != args.cells:
        parser.error("--cells must be strictly increasing")
    if len(set(args.degrees)) != len(args.degrees) or sorted(args.degrees) != args.degrees:
        parser.error("--degrees must be strictly increasing")

    with args.reference.open(newline="") as stream:
        reference_rows = list(csv.DictReader(stream))
    span = max(float(row["T"]) for row in reference_rows) - min(
        float(row["T"]) for row in reference_rows)
    print(f"Cantera points={len(reference_rows)} temperature_span_K={span:.9g}",
          flush=True)

    executable = ROOT / "build/reactive_flame_resolved"
    results = ROOT / "verification/results"
    results.mkdir(parents=True, exist_ok=True)
    measured = []
    failed = False
    for method in args.methods:
        for degree in args.degrees:
            for cells in args.cells:
                name = f"flame_{method}_p{degree}_n{cells}"
                command = ["mpirun", "--bind-to", "none", "-np", str(args.mpi_ranks),
                           str(executable), str(ROOT / "cases/h2o2.mech"),
                           str(ROOT / "cases/h2o2.transport"),
                           str(args.reference), method, str(cells), str(degree)]
                try:
                    run = subprocess.run(command, cwd=ROOT, text=True,
                                         capture_output=True, check=False)
                except OSError as error:
                    print(f"RESULT {name} FAIL {error}", flush=True)
                    failed = True
                    continue
                (results / f"{name}.log").write_text(run.stdout + run.stderr)
                if run.returncode:
                    print(f"RESULT {name} FAIL {run.stderr.strip()}", flush=True)
                    failed = True
                    continue
                try:
                    fields = dict(part.split("=", 1)
                                  for part in run.stdout.strip().split())
                    row = {"method": method, "degree": degree, "cells": cells}
                    for key, value in fields.items():
                        if key not in ("method", "degree", "cells"):
                            row[key] = float(value)
                    if any(not math.isfinite(v) for v in row.values()
                           if isinstance(v, float)):
                        raise ValueError("nonfinite metric")
                except (ValueError, KeyError) as error:
                    print(f"RESULT {name} FAIL malformed metrics: {error}",
                          flush=True)
                    failed = True
                    continue
                measured.append(row)
                print(run.stdout.strip(), flush=True)

    metrics_file = results / "resolved_flame_metrics.csv"
    if measured:
        columns = list(measured[0])
        with metrics_file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(measured)
    else:
        metrics_file.write_text("")

    for method in args.methods:
        for degree in args.degrees:
            sequence = [next((row for row in measured
                              if row["method"] == method and
                              row["degree"] == degree and
                              row["cells"] == cells), None)
                        for cells in args.cells]
            if any(row is None for row in sequence):
                failed = True
                continue
            errors = [row["T_rms_K"] for row in sequence]
            for n_left, n_right, left, right in zip(
                    args.cells[:-1], args.cells[1:], errors[:-1], errors[1:]):
                ratio = left / right if left > 0 and right > 0 else float("nan")
                observed = (math.log(ratio) / math.log(n_right / n_left)
                            if math.isfinite(ratio) else float("nan"))
                print(f"refinement method={method} degree={degree} "
                      f"cells={n_left}->{n_right} T_rms_ratio={ratio:.9g} "
                      f"observed_order={observed:.9g}",
                      flush=True)
                if not math.isfinite(observed) or right >= left:
                    print(f"RESULT flame_projection FAIL: no error decrease for {method} p={degree}",
                          flush=True)
                    failed = True
            for metric in ("interior_T_rate_rms_K_per_s",
                           "interior_mass_rate_rms_per_s",
                           "interior_Y_rate_rms_max_per_s"):
                values = ",".join(f"{row[metric]:.9g}" for row in sequence)
                print(f"residual_trend method={method} degree={degree} "
                      f"metric={metric} values={values}", flush=True)
    for method in args.methods:
        finest = next((row for row in measured
                       if row["method"] == method and
                       row["degree"] == args.degrees[-1] and
                       row["cells"] == args.cells[-1]), None)
        if finest is None:
            failed = True
            continue
        if finest["T_rms_K"] > args.rms_tolerance:
            print(f"RESULT flame_projection FAIL: {method} finest "
                  f"T_rms_K={finest['T_rms_K']:.9g} exceeds "
                  f"{args.rms_tolerance:.9g}", flush=True)
            failed = True
        if finest["T_max_K"] > args.max_tolerance:
            print(f"RESULT flame_projection FAIL: {method} finest "
                  f"T_max_K={finest['T_max_K']:.9g} exceeds "
                  f"{args.max_tolerance:.9g}", flush=True)
            failed = True
        if finest["conservative_mean_error"] > 1e-6:
            print(f"RESULT flame_projection FAIL: {method} conservative mean "
                  f"error={finest['conservative_mean_error']:.9g}", flush=True)
            failed = True
    if not failed:
        print("RESULT flame_projection PASS", flush=True)
    print("Steady residual rates are diagnostics; Cantera transport and boundary "
          "models are not identical to this solver.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
