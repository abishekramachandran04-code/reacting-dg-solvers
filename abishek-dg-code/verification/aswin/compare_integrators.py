"""Compare selectable IMEX and LSERK integrators from an existing saved initial state."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from run_comparison import ROOT, VARIANTS, launch, raw_profile, save

METHODS = {"imex_chemistry": ("imex", "chemistry"), "imex_coupled": ("imex", "coupled"),
           "lserk2": ("lserk2", "chemistry"), "lserk3": ("lserk3", "chemistry"),
           "lserk4": ("lserk4", "chemistry")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved-case", type=Path, required=True)
    parser.add_argument("--case", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--integrators", default="imex_chemistry,lserk2,lserk3,lserk4")
    parser.add_argument("--schemes", default="hllc_br2")
    parser.add_argument("--final-time", type=float, default=2e-8)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--cfl", type=float, default=.15)
    parser.add_argument("--diffusion-cfl", type=float, default=.5)
    parser.add_argument("--chemistry-cfl", type=float, default=.5)
    parser.add_argument("--dt-max", type=float, default=1e100)
    parser.add_argument("--max-steps", type=int, default=1000000)
    parser.add_argument("--executable", type=Path, default=ROOT / "build/reactive_aswin_comparison")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    methods, schemes = args.integrators.split(","), args.schemes.split(",")
    available = {f + "_" + v for f, v in VARIANTS}
    if (len(set(methods)) != len(methods) or any(m not in METHODS for m in methods) or
            "imex_chemistry" not in methods):
        parser.error("Select distinct integrators including imex_chemistry as the comparison reference")
    if len(set(schemes)) != len(schemes) or any(s not in available for s in schemes):
        parser.error("Unknown or repeated flux/viscous scheme")
    if (args.ranks < 1 or args.ranks > 4 or args.max_steps < 1 or not 0 < args.cfl <= .2 or
            not 0 < args.diffusion_cfl <= 1 or not 0 < args.chemistry_cfl <= 1 or
            any(not math.isfinite(v) or v <= 0 for v in (args.final_time, args.dt_max))):
        parser.error("Invalid rank count, timestep or safety factors")
    saved, executable = args.saved_case.resolve(), args.executable.resolve()
    data = saved.parent / "data"
    initial = saved / "initial.txt"
    if not initial.is_file() or not executable.is_file() or not (data / "aswin.mech").is_file():
        parser.error("Missing saved initial state, chemistry or executable")
    output = (args.output or ROOT / "verification/results" /
              ("lserk_comparison_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    fingerprint = hashlib.sha256()
    for path in sorted([*(ROOT / "include").glob("*.h"), *(ROOT / "source").glob("*.cc"),
                        ROOT / "verification/aswin/ComparisonRunner.cc"]):
        fingerprint.update(str(path.relative_to(ROOT)).encode()); fingerprint.update(path.read_bytes())
    save(output / "manifest.json", {
        "saved_case": str(saved), "initial_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
        "solver_source_sha256": fingerprint.hexdigest(), "case": args.case,
        "final_time": args.final_time, "ranks": args.ranks, "cfl": args.cfl,
        "diffusion_cfl": args.diffusion_cfl, "chemistry_cfl": args.chemistry_cfl,
        "dt_max": args.dt_max, "max_steps": args.max_steps, "integrators": methods, "schemes": schemes,
        "mass_matrix": "exact", "correction": "aswin", "Aswin_rerun": False})
    runs, fields, initial_fields, failures = {}, {}, {}, []
    print(f"OUTPUT {output}", flush=True)
    for method in methods:
        integrator, split = METHODS[method]
        for scheme in schemes:
            flux, viscous = scheme.split("_")
            label = method + "_" + scheme
            run = output / label; run.mkdir()
            command = ["mpirun", "--bind-to", "none", "-np", args.ranks, executable,
                       "--case", args.case, "--mechanism", data / "aswin.mech",
                       "--transport", data / "aswin.transport", "--chemistry-check", data / "chemistry_check.txt",
                       "--initial", initial, "--output", run, "--flux", flux, "--viscous", viscous,
                       "--correction", "aswin", "--mass-matrix", "exact", "--time-integrator", integrator,
                       "--implicit-split", split, "--cfl", args.cfl, "--diffusion-cfl", args.diffusion_cfl,
                       "--chemistry-cfl", args.chemistry_cfl, "--dt-max", args.dt_max,
                       "--final-time", args.final_time, "--max-steps", args.max_steps, "--limiter", 0]
            try:
                wall = launch(command, ROOT, run / "run.log")
                runs[label] = json.loads((run / "summary.json").read_text())
                runs[label]["process_wall_seconds"] = wall
                fields[label] = raw_profile(run / "final.csv")
                initial_fields[label] = raw_profile(run / "initial.csv")
            except (RuntimeError, ValueError, OSError) as error:
                failures.append({"run": label, "error": str(error)})
                print(f"FAILED {label}: {error}", flush=True)
            save(output / "progress.json", {"runs": runs, "failures": failures})
    rows = []
    for scheme in schemes:
        reference = "imex_chemistry_" + scheme
        if reference not in runs: continue
        for method in methods:
            label = method + "_" + scheme
            if label not in runs: continue
            if not all(np.array_equal(initial_fields[reference][k], initial_fields[label][k])
                       for k in initial_fields[reference]):
                raise ValueError("Initial profiles differ between integrators")
            if not np.array_equal(fields[reference]["x"], fields[label]["x"]):
                raise ValueError("Final coordinates differ between integrators")
            baseline, actual = runs[reference], runs[label]
            row = {"scheme": scheme, "integrator": method, "steps": actual["steps"], "retries": actual["retries"],
                   "dt_min": actual["dt_min"], "dt_max": actual["dt_max"],
                   "process_wall_s": actual["process_wall_seconds"], "step_wall_s": actual["step_wall_seconds"],
                   "process_speedup_vs_imex": baseline["process_wall_seconds"] / actual["process_wall_seconds"],
                   "solver_speedup_vs_imex": baseline["step_wall_seconds"] / actual["step_wall_seconds"],
                   "chemistry_limit_s": actual["chemistry_limit_seconds"]}
            for field in ("p", "T", "u"):
                row[field + "_difference_Linf"] = float(np.max(np.abs(fields[label][field] - fields[reference][field])))
            row["Y_difference_Linf"] = max(float(np.max(np.abs(fields[label][k] - fields[reference][k])))
                                           for k in fields[reference] if k.startswith("Y_"))
            rows.append(row)
            print(f"{scheme} {method}: {actual['steps']} steps, "
                  f"solver speedup {row['solver_speedup_vs_imex']:.3f}x, "
                  f"pressure difference {row['p_difference_Linf']:.6g} Pa", flush=True)
    save(output / "comparison.json", {"runs": runs, "comparisons": rows, "failures": failures})
    if rows:
        with (output / "timing.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"RESULTS {output}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
