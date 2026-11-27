"""Matched, stage-only native and Callgrind profiles of Aswin and LSERK2."""
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verification/aswin"))
from prepare import ASWIN
from run_comparison import launch, raw_profile, save
from report_profiles import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved-case", type=Path, required=True)
    parser.add_argument("--mode", choices=("native", "callgrind"), default="native")
    parser.add_argument("--schemes", default="lf_sipg,lf_br2,hllc_sipg,hllc_br2")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--profile-rank", type=int, default=3)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--dt", type=float, default=1e-9)
    parser.add_argument("--build", type=Path, default=ROOT / "build-profile")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline-check", action="store_true",
                        help="Also run production executables and compare final nodal profiles")
    args = parser.parse_args()
    steps = args.steps or (32 if args.mode == "native" else 2)
    repetitions = args.repeat or (3 if args.mode == "native" else 1)
    schemes = args.schemes.split(",")
    if (steps < 1 or repetitions < 1 or args.warmup < 0 or args.ranks != 4 or
            not 0 <= args.profile_rank < args.ranks or not math.isfinite(args.dt) or args.dt <= 0 or
            len(set(schemes)) != len(schemes) or any(s not in ("lf_sipg", "lf_br2", "hllc_sipg", "hllc_br2") for s in schemes)):
        parser.error("Use four ranks, positive steps/repetitions/dt, and distinct known schemes")
    saved = args.saved_case.resolve()
    initial, data = saved / "initial.txt", saved.parent / "data"
    header = initial.read_text().splitlines()[0].split()
    cells, degree, length = int(header[1]), int(header[2]), float(header[4])
    if cells % args.ranks:
        parser.error("Mesh must partition equally in Aswin")
    output = (args.output or ROOT / "verification/results" /
              ("profiles_" + args.mode + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    build = args.build.resolve()
    suffix = "profile" if args.mode == "native" else "callgrind"
    executables = {"aswin": build / ("aswin_" + suffix), "ours": build / ("ours_" + suffix)}
    for executable in executables.values():
        if not executable.is_file(): parser.error(f"Missing executable: {executable}")
    total_steps = args.warmup + steps
    duration = total_steps * args.dt
    save(output / "manifest.json", {
        "mode": args.mode, "warmup_steps": args.warmup, "measured_steps": steps,
        "repetitions": repetitions, "mpi_ranks": args.ranks, "profile_rank": args.profile_rank,
        "dt": args.dt, "final_time": duration, "cells": cells, "degree": degree,
        "saved_case": str(saved), "schemes": schemes,
        "source_hashes": json.loads((build / "generated/sources.json").read_text()),
        "note": "Native times include probe overhead; Callgrind contains no function timing probes. Callgrind wall times are not performance results."})
    print(f"OUTPUT {output}", flush=True)
    prior_env = dict(os.environ)
    runs, failures = [], []
    for repetition in range(repetitions):
        for label in ["aswin", *schemes]:
            directory = output / (label + f"_r{repetition}")
            directory.mkdir()
            native = directory / "native"; native.mkdir()
            os.environ.update(DG_PROFILE_MODE=args.mode, DG_PROFILE_DIR=str(native),
                              DG_PROFILE_WARMUP=str(args.warmup), DG_PROFILE_STEPS=str(steps))
            if label == "aswin":
                (directory / "soln").mkdir()
                shutil.copyfile(ASWIN / "mech/h2_sandiego.yaml", directory / "mechanism.yaml")
                shutil.copyfile(ASWIN / "run-ne16-np384-o2-flag/adiabatic_flame.csv", directory / "adiabatic_flame.csv")
                (directory / "input.in").write_text("\n".join(map(str, [cells // args.ranks, degree, 2,
                    args.dt, duration, total_steps + 2, 2, length, 0, "mechanism.yaml"])) + "\n")
                command = [executables["aswin"]]
            else:
                flux, viscous = label.split("_")
                command = [executables["ours"], "--case", "2", "--mechanism", data / "aswin.mech",
                    "--transport", data / "aswin.transport", "--chemistry-check", data / "chemistry_check.txt",
                    "--initial", initial, "--output", directory / "solution", "--flux", flux, "--viscous", viscous,
                    "--correction", "aswin", "--mass-matrix", "exact", "--time-integrator", "lserk2",
                    "--fixed-dt", args.dt, "--final-time", duration, "--max-steps", total_steps + 2, "--limiter", "0"]
            if args.mode == "callgrind":
                command = [sys.executable, Path(__file__).with_name("rank_runner.py"),
                           "--rank", args.profile_rank, "--directory", directory, "--", *command]
            try:
                wall = launch(["mpirun", "--bind-to", "none", "-np", args.ranks, *command], directory, directory / "run.log")
                if len(list(native.glob("rank_*.csv"))) != args.ranks:
                    raise ValueError("Profile window did not complete on all ranks")
                if label != "aswin":
                    summary = json.loads((directory / "solution/summary.json").read_text())
                    if summary["retries"] or summary["chemistry_limit_seconds"]:
                        raise ValueError("Profile did not use the requested fixed-step path")
                runs.append({"label": label, "repeat": repetition, "directory": str(directory), "process_wall_seconds": wall})
            except (RuntimeError, OSError, ValueError) as error:
                failures.append({"label": label, "repeat": repetition, "error": str(error)})
                print(f"FAILED {label}: {error}", flush=True)
            save(output / "progress.json", {"runs": runs, "failures": failures})
    os.environ.clear(); os.environ.update(prior_env)
    if args.baseline_check:
        # Check identical arithmetic results on the same short trajectory. No
        # long reference simulation is needed, and baseline files are separate.
        for label in ["aswin", *schemes]:
            first = output / (label + "_r0")
            if not first.is_dir(): continue
            baseline = output / (label + "_production"); baseline.mkdir()
            if label == "aswin":
                for file in ("input.in", "mechanism.yaml", "adiabatic_flame.csv"):
                    shutil.copyfile(first / file, baseline / file)
                (baseline / "soln").mkdir()
                command = [ROOT / "build-aswin/aswin_reference"]
            else:
                flux, viscous = label.split("_")
                command = [ROOT / "build/reactive_aswin_comparison", "--case", "2", "--mechanism", data / "aswin.mech",
                    "--transport", data / "aswin.transport", "--initial", initial, "--output", baseline / "solution",
                    "--flux", flux, "--viscous", viscous, "--correction", "aswin", "--mass-matrix", "exact",
                    "--time-integrator", "lserk2", "--fixed-dt", args.dt, "--final-time", duration,
                    "--max-steps", total_steps + 2, "--limiter", "0"]
            launch(["mpirun", "--bind-to", "none", "-np", args.ranks, *command], baseline, baseline / "run.log")
            if label == "aswin":
                files = sorted((first / "soln").glob("*.out"))
                equal = all(p.read_bytes() == (baseline / "soln" / p.name).read_bytes() for p in files)
            else:
                equal = (first / "solution/final.csv").read_bytes() == (baseline / "solution/final.csv").read_bytes()
            if not equal: failures.append({"label": label, "error": "Profiling output differs from production"})
            print(f"PRODUCTION EQUIVALENCE {label}: {'PASS' if equal else 'FAIL'}", flush=True)
    save(output / "progress.json", {"runs": runs, "failures": failures})
    report(output)
    print(f"RESULTS {output}", flush=True)
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
