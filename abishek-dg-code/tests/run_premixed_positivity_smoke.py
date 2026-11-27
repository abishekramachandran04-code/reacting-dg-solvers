#!/usr/bin/env python3
"""One-step correction/rank checks using saved Aswin initial data; no reference run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification/aswin"))
from run_comparison import metrics, read_profile, pressure_trace_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "verification/results/aswin_coarse/premixed")
    parser.add_argument("--corrections", default="aswin,conservative")
    parser.add_argument("--mass-matrix", choices=("exact", "lobatto"), default="exact")
    args = parser.parse_args()
    reference = args.reference.resolve()
    data = reference.parent / "data"
    expected = read_profile(reference / "aswin/initial.csv")
    output = Path(tempfile.mkdtemp(prefix="premixed_correction_smoke_",
                                 dir=ROOT / "verification/results"))
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", DEAL_II_NUM_THREADS="1")
    results = []
    for correction in args.corrections.split(","):
        for flux, viscous in ((f, v) for f in ("lf", "hllc") for v in ("sipg", "br2")):
            profiles = []
            for ranks in (1, 4):
                run = output / f"{correction}_{flux}_{viscous}_r{ranks}"
                command = ["mpirun", "--bind-to", "none", "-np", str(ranks),
                           str(ROOT / "build/reactive_aswin_comparison"), "--case", "2",
                           "--initial", str(reference / "initial.txt"),
                           "--mechanism", str(data / "aswin.mech"),
                           "--transport", str(data / "aswin.transport"),
                           "--chemistry-check", str(data / "chemistry_check.txt"),
                           "--output", str(run), "--flux", flux, "--viscous", viscous,
                           "--correction", correction, "--mass-matrix", args.mass_matrix,
                           "--final-time", "1e-12", "--dt-max", "1e-12"]
                process = subprocess.run(command, cwd=ROOT, env=environment,
                                         capture_output=True, text=True, timeout=60)
                (output / (run.name + ".log")).write_text(process.stdout + process.stderr)
                if process.returncode:
                    raise RuntimeError(process.stdout + process.stderr)
                summary = json.loads((run / "summary.json").read_text())
                expected_mass = "exact_Gauss" if args.mass_matrix == "exact" else "nodal_Gauss_Lobatto"
                if summary["mass_matrix"] != expected_mass:
                    raise AssertionError("Requested mass matrix was not used")
                if summary["steps"] != 1 or summary["final_time"] != 1e-12:
                    raise AssertionError("Smoke must take exactly one tiny timestep")
                initial = metrics(expected, read_profile(run / "initial.csv"))
                stats = summary["positivity_initial"]
                if correction != "aswin" and stats["max_relative_mean_error"] > 1e-10:
                    raise AssertionError("Initial correction changed conserved means")
                if stats["density_cells"] or stats["thermodynamic_cells"]:
                    raise AssertionError("Premixed initial correction altered fluid variables")
                trace = pressure_trace_diagnostics(run / "initial.csv", expected)
                if correction == "conservative" and (stats["min_pressure_factor"] < 1 or
                        stats["pressure_skipped_cells"] or stats["max_face_pressure_change_after_Pa"] > 1e-5):
                    raise AssertionError("Premixed face pressure repair failed")
                results.append({"variant": f"{flux}/{viscous}", "correction": correction,
                                "mass_matrix": expected_mass, "ranks": ranks,
                                "initial_T_Linf_K": initial["T"]["Linf"],
                                "initial_p_Linf_Pa": initial["p"]["Linf"],
                                "statistics": stats, "pressure_traces_initial": trace})
                profiles.append(read_profile(run / "final.csv"))
                print(f"PASS {correction} {flux}/{viscous} ranks={ranks} one step: "
                      f"initial T error={initial['T']['Linf']:.6g} K, "
                      f"p error={initial['p']['Linf']:.6g} Pa, face jump={trace['max_face_jump_Pa']:.6g} Pa", flush=True)
            rank_error = 0.0
            for field in profiles[0]:
                if field in ("x", "time"):
                    continue
                a = np.interp(expected["x"], profiles[0]["x"], profiles[0][field])
                b = np.interp(expected["x"], profiles[1]["x"], profiles[1][field])
                rank_error = max(rank_error, float(np.max(np.abs(a - b)) /
                                                  max(1.0, np.max(np.abs(a)))))
            if rank_error > 1e-9:
                raise AssertionError(f"Rank-dependent solution: {rank_error}")
            print(f"PASS {correction} {flux}/{viscous} one/four-rank scaled error={rank_error:.3g}", flush=True)
    (output / "smoke.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"{len(results)} one-step runs complete: {output}")


if __name__ == "__main__":
    main()
