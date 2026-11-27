"""Short matched-duration timing probe using an existing Aswin comparison initial state.

No Aswin run is repeated. Both our splits use the same saved chemistry, mesh,
initial state, exact mass, Aswin correction, CFL, and physical final time.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

from run_comparison import ROOT, VARIANTS, launch, raw_profile, save
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved-case", type=Path, required=True,
                        help="Existing premixed case directory containing initial.txt")
    parser.add_argument("--final-time", type=float, default=2e-8)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--schemes", default="hllc_br2",
                        help="Comma-separated lf_sipg,lf_br2,hllc_sipg,hllc_br2; or all")
    parser.add_argument("--cfl", type=float, default=0.15)
    parser.add_argument("--diffusion-cfl", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--executable", type=Path, default=ROOT / "build/reactive_aswin_comparison")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    schemes = VARIANTS if args.schemes == "all" else [tuple(s.split("_")) for s in args.schemes.split(",")]
    if not schemes or len(set(schemes)) != len(schemes) or any(s not in VARIANTS for s in schemes):
        parser.error("Unknown or repeated spatial scheme")
    saved = args.saved_case.resolve()
    data = saved.parent / "data"
    if not (saved / "initial.txt").is_file() or not (data / "aswin.mech").is_file():
        parser.error("Saved case must have initial.txt and ../data/aswin.mech")
    if args.ranks < 1 or args.ranks > 4 or not np.isfinite(args.final_time) or args.final_time <= 0:
        parser.error("Use 1--4 ranks and positive finite final time")
    output = (args.output or ROOT / "verification/results" /
              ("chemistry_split_probe_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    save(output / "manifest.json", {
        "saved_case": str(saved), "initial_sha256": hashlib.sha256((saved / "initial.txt").read_bytes()).hexdigest(),
        "final_time": args.final_time, "ranks": args.ranks, "cfl": args.cfl,
        "diffusion_cfl": args.diffusion_cfl, "max_steps": args.max_steps,
        "mass_matrix": "exact", "correction": "aswin", "scope": "short timing probe, not long-time validation"})
    summaries = {}
    profiles = {}
    for split in ("coupled", "chemistry"):
        for flux, viscous in schemes:
            label = f"{split}_{flux}_{viscous}"
            run = output / label
            run.mkdir()
            command = ["mpirun", "--bind-to", "none", "-np", args.ranks, args.executable.resolve(),
                       "--case", 2, "--mechanism", data / "aswin.mech",
                       "--transport", data / "aswin.transport", "--chemistry-check", data / "chemistry_check.txt",
                       "--initial", saved / "initial.txt", "--output", run,
                       "--flux", flux, "--viscous", viscous, "--correction", "aswin", "--mass-matrix", "exact",
                       "--implicit-split", split, "--cfl", args.cfl, "--diffusion-cfl", args.diffusion_cfl,
                       "--final-time", args.final_time, "--max-steps", args.max_steps, "--limiter", 0]
            wall = launch(command, ROOT, run / "run.log")
            summaries[label] = json.loads((run / "summary.json").read_text())
            summaries[label]["process_wall_seconds"] = wall
            profiles[label] = raw_profile(run / "final.csv")
    rows = []
    for flux, viscous in schemes:
        control, new = f"coupled_{flux}_{viscous}", f"chemistry_{flux}_{viscous}"
        a, b = summaries[control], summaries[new]
        first = raw_profile(output / control / "initial.csv")
        second = raw_profile(output / new / "initial.csv")
        if not all(np.array_equal(first[k], second[k]) for k in first):
            raise ValueError("Initial profiles differ between splits")
        if not np.array_equal(profiles[control]["x"], profiles[new]["x"]):
            raise ValueError("Final profile coordinates differ")
        row = {"scheme": f"{flux.upper()}/{viscous.upper()}",
               "coupled_steps": a["steps"], "chemistry_steps": b["steps"],
               "coupled_step_wall_s": a["step_wall_seconds"], "chemistry_step_wall_s": b["step_wall_seconds"],
               "solver_speedup": a["step_wall_seconds"] / b["step_wall_seconds"],
               "process_speedup": a["process_wall_seconds"] / b["process_wall_seconds"],
               "coupled_retries": a["retries"], "chemistry_retries": b["retries"]}
        for name in ("p", "T", "u"):
            row[name + "_difference_Linf"] = float(np.max(np.abs(profiles[new][name] - profiles[control][name])))
        rows.append(row)
        print(f"{row['scheme']}: solver speedup {row['solver_speedup']:.3f}x; "
              f"steps {a['steps']} -> {b['steps']}; pressure difference {row['p_difference_Linf']:.6g} Pa", flush=True)
    save(output / "comparison.json", {"runs": summaries, "comparisons": rows})
    with (output / "timing.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"RESULTS {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
