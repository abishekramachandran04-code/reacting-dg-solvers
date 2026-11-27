"""User-run baselines for the ADG paper's two examples, using unchanged physics.

No new transport model is selected. Read README.md before treating a difference
from the paper as a numerical error: mechanism, temperature and boundary/setup
differences are explicitly retained in every report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

from common import ROOT, sha256, text_values


def integer_list(value):
    try:
        values = [int(v) for v in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error
    if not values or any(v < 0 for v in values) or values != sorted(set(values)):
        raise argparse.ArgumentTypeError("expected increasing distinct nonnegative integers")
    return values


def method_list(value):
    values = value.split(",")
    if not values or len(set(values)) != len(values) or any(v not in {"sipg", "br2", "none"} for v in values):
        raise argparse.ArgumentTypeError("expected sipg,br2,none choices")
    return values


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_digest():
    paths = list((ROOT / "source").glob("*.cc")) + list((ROOT / "include").glob("*.h"))
    for pattern in ("*.cc", "*.h", "*.py", "paper_reference.json"):
        paths.extend(Path(__file__).parent.glob(pattern))
    return digest({str(p.relative_to(ROOT)): sha256(p) for p in sorted(paths)})


def run_logged(command, directory, manifest):
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {**manifest, "returncode": None, "actual_command": command}
    (directory / "invocation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (directory / "run.log").open("w") as stream:
        stream.write("COMMAND " + shlex.join(command) + "\n"); stream.flush()
        try:
            with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                try:
                    for line in process.stdout:
                        stream.write(line); stream.flush()
                        print(line, end="", flush=True)
                    returncode = process.wait()
                except KeyboardInterrupt:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
                    manifest.update(returncode=process.returncode, interrupted=True)
                    (directory / "invocation.json").write_text(json.dumps(manifest, indent=2) + "\n")
                    raise
        except OSError as error:
            stream.write("LAUNCH FAILED: " + str(error) + "\n")
            manifest["launch_error"] = str(error)
            returncode = 127
    manifest["returncode"] = returncode
    (directory / "invocation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return returncode


def refinement_reports(records):
    from analyze import profile_difference
    result = []
    for axis in ("space", "time"):
        groups = {}
        for record in records:
            if record["analysis"]["numerical_health"] != "PASS":
                continue
            cfg = record["settings"]
            key = (cfg["case"], cfg["method"], cfg["flux"], cfg["degree"],
                   cfg["factor"] if axis == "space" else cfg["cells"])
            groups.setdefault(key, []).append(record)
        for key, group in groups.items():
            variable = "cells" if axis == "space" else "factor"
            group.sort(key=lambda item: item["settings"][variable])
            if len(group) < 2:
                continue
            pairs = []
            for a, b in zip(group, group[1:]):
                pair = {"first": a["settings"][variable], "second": b["settings"][variable]}
                try:
                    pair["rms_difference"] = profile_difference(Path(a["directory"]), Path(b["directory"]))
                except Exception as error:
                    pair["error"] = str(error)
                if axis == "time":
                    first_steps = a["analysis"]["observations"]["steps"]
                    second_steps = b["analysis"]["observations"]["steps"]
                    pair["accepted_step_count_ratio"] = second_steps / max(first_steps, 1)
                    pair["step_refinement_status"] = ("REFINED" if second_steps > 1.2 * first_steps
                                                      else "OUTPUT_EVENTS_OR_OTHER_CAP_DOMINATE")
                pairs.append(pair)
            decrease = {}
            if len(pairs) >= 2 and all("rms_difference" in pair for pair in pairs):
                for field in pairs[0]["rms_difference"]:
                    values = [pair["rms_difference"][field] for pair in pairs]
                    decrease[field] = {"decreasing": all(b < a for a, b in zip(values, values[1:])),
                                       "differences": values}
            result.append({"axis": axis, "group": list(key), "pairs": pairs,
                           "successive_difference_checks": decrease,
                           "note": "Self-convergence diagnostic; shocks/limiting and unequal refinement ratios preclude assuming formal order."})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("both", "autoignition", "detonation"), default="both")
    parser.add_argument("--mpi-ranks", type=int, default=4)
    parser.add_argument("--mode", choices=("smoke", "baseline", "refinement"), default="smoke")
    parser.add_argument("--methods", type=method_list, default=["sipg"])
    parser.add_argument("--auto-cells", type=integer_list)
    parser.add_argument("--det-cells", type=integer_list)
    parser.add_argument("--auto-degrees", type=integer_list)
    parser.add_argument("--det-degrees", type=integer_list)
    parser.add_argument("--time-factors", type=integer_list, default=[1],
                        help="divide CFL and dt-max by each factor for time refinement")
    parser.add_argument("--auto-flux", choices=("lf", "hllc", "hllc_lm"), default="lf")
    parser.add_argument("--det-flux", choices=("lf", "hllc", "hllc_lm"), default="hllc")
    parser.add_argument("--auto-final-time", type=float)
    parser.add_argument("--det-final-time", type=float)
    parser.add_argument("--auto-pressure", type=float, default=101325)
    parser.add_argument("--hotspot-sigma", type=float, default=0.00025)
    parser.add_argument("--phi", type=float, default=0.4895)
    parser.add_argument("--nitrogen-oxygen", type=float, default=3.76)
    parser.add_argument("--det-temperature", type=float, default=300)
    parser.add_argument("--det-pressure", type=float, default=6670)
    parser.add_argument("--shock-position", type=float, default=0.01)
    parser.add_argument("--cfl", type=float, default=0.08)
    parser.add_argument("--dt-max", type=float, default=1e100)
    parser.add_argument("--history-points", type=int)
    parser.add_argument("--profile-points", type=int)
    parser.add_argument("--max-steps", type=int, default=2000000)
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--limiter", type=int, choices=(0, 1), default=1)
    parser.add_argument("--conservation-tolerance", type=float, default=1e-6)
    parser.add_argument("--mechanism", type=Path, default=ROOT / "cases/h2o2.mech")
    parser.add_argument("--transport", type=Path, default=ROOT / "cases/h2o2.transport")
    parser.add_argument("--yaml", type=Path, default=ROOT / "cases/h2o2.yaml")
    parser.add_argument("--phase", default="ohmech")
    parser.add_argument("--executable", type=Path, default=ROOT / "build/reactive_adg_benchmark")
    parser.add_argument("--results", type=Path, default=ROOT / "verification/results/adg")
    parser.add_argument("--resume", action="store_true", help="reuse completed runs with matching inputs/source/executable hashes")
    parser.add_argument("--analyze-existing", action="store_true", help="analyze matching saved runs; never launch solver or CJ preparation")
    parser.add_argument("--dry-run", action="store_true", help="print commands without preparing states or running anything")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--auto-reference", type=Path, help="optional digitized Figure 4 SA profiles in SI units")
    parser.add_argument("--fit-left", type=float, default=0.04)
    parser.add_argument("--fit-right", type=float, default=0.15)
    parser.add_argument("--require-detonation-paper-bounds", action="store_true",
                        help="explicit user-selected gate on model-variant Table 2 deviations")
    parser.add_argument("--paper-speed-bound-percent", type=float, default=5)
    parser.add_argument("--paper-pressure-bound-percent", type=float, default=10)
    parser.add_argument("--paper-temperature-bound-percent", type=float, default=10)
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    refinement = args.mode == "refinement"
    if args.auto_cells is None:
        args.auto_cells = [16] if smoke else [64, 128, 256] if refinement else [128]
    if args.det_cells is None:
        args.det_cells = [32] if smoke else [250, 500, 1000, 2000] if refinement else [2000]
    args.auto_degrees = [1] if args.auto_degrees is None else args.auto_degrees
    args.det_degrees = ([1] if smoke else [2]) if args.det_degrees is None else args.det_degrees
    args.auto_final_time = (1e-9 if smoke else 1.4e-4) if args.auto_final_time is None else args.auto_final_time
    args.det_final_time = (1e-9 if smoke else 9e-5) if args.det_final_time is None else args.det_final_time
    args.history_points = (4 if smoke else 200) if args.history_points is None else args.history_points
    selected = ["autoignition", "detonation"] if args.case == "both" else [args.case]
    if (args.mpi_ranks < 1 or min(args.auto_cells + args.det_cells) < max(2, args.mpi_ranks) or min(args.time_factors) < 1
            or not 0 < args.cfl <= 0.2 or args.history_points < 1
            or args.max_steps < 1 or args.progress_every < 1
            or args.profile_points is not None and args.profile_points < 16
            or not 0 <= args.fit_left < args.fit_right <= 0.2
            or not 0 < args.shock_position < 0.2):
        parser.error("invalid mesh/time/output/fit configuration")
    for value in (args.auto_final_time, args.det_final_time, args.auto_pressure,
                  args.hotspot_sigma, args.phi, args.nitrogen_oxygen, args.det_temperature,
                  args.det_pressure, args.dt_max, args.conservation_tolerance,
                  args.paper_speed_bound_percent, args.paper_pressure_bound_percent,
                  args.paper_temperature_bound_percent):
        if not math.isfinite(value) or value <= 0:
            parser.error("physical/time/tolerance values must be finite and positive")
    for attribute in ("mechanism", "transport", "yaml", "results", "executable"):
        setattr(args, attribute, getattr(args, attribute).resolve())
    if not args.mechanism.is_file() or any(m != "none" for m in args.methods) and not args.transport.is_file():
        parser.error("mechanism or required transport table is missing")
    if not args.dry_run and not args.analyze_existing and not args.executable.is_file():
        parser.error("build reactive_adg_benchmark first (see verification/adg/README.md)")
    code_hash = source_digest()
    input_hashes = {"source": code_hash, "mechanism": sha256(args.mechanism),
                    "transport": sha256(args.transport) if args.transport.is_file() else None,
                    "executable": sha256(args.executable) if args.executable.is_file() else None}
    cj_file, preparation_error = None, None
    if "detonation" in selected:
        if not args.yaml.is_file():
            parser.error("CJ preparation YAML is missing")
        preparation = {"yaml": sha256(args.yaml), "mechanism": input_hashes["mechanism"],
                       "T0": args.det_temperature, "p0": args.det_pressure, "phase": args.phase,
                       "generator": sha256(Path(__file__).with_name("prepare_detonation.py")),
                       "common": sha256(Path(__file__).with_name("common.py"))}
        cj_file = args.results / "initial_states" / f"cj_{digest(preparation)[:16]}.txt"
        if args.dry_run:
            print("PREPARE (if missing): " + shlex.join([
                sys.executable, str(Path(__file__).with_name("prepare_detonation.py")),
                "--yaml", str(args.yaml), "--phase", args.phase,
                "--mechanism", str(args.mechanism), "--pressure", str(args.det_pressure),
                "--temperature", str(args.det_temperature), "--output", str(cj_file)]))
        elif not cj_file.is_file() and not args.analyze_existing:
            from prepare_detonation import prepare
            print("Preparing current ideal-gas CJ/frozen-shock reference", flush=True)
            try:
                prepare(args.yaml, args.phase, args.mechanism, args.det_pressure,
                        args.det_temperature, cj_file)
            except Exception as error:
                preparation_error = str(error)
                print("CJ PREPARATION FAILED: " + preparation_error, file=sys.stderr, flush=True)
        if cj_file.is_file() and text_values(cj_file).get("mechanism_sha256") != input_hashes["mechanism"]:
            parser.error("CJ state does not match runtime mechanism")
        input_hashes["CJ_preparation"] = digest(preparation)
    plans = []
    for case in selected:
        cells_list = args.auto_cells if case == "autoignition" else args.det_cells
        degrees = args.auto_degrees if case == "autoignition" else args.det_degrees
        final_time = args.auto_final_time if case == "autoignition" else args.det_final_time
        flux = args.auto_flux if case == "autoignition" else args.det_flux
        points = args.profile_points or max(4096, 8 * max(cells_list))
        for method in args.methods:
            for degree in degrees:
                for cells in cells_list:
                    for factor in args.time_factors:
                        settings = {"case": case, "method": method, "flux": flux, "degree": degree,
                                    "cells": cells, "factor": factor, "final_time": final_time,
                                    "mode": args.mode, "mpi_ranks": args.mpi_ranks}
                        command = ["mpirun", "--bind-to", "none", "-np", str(args.mpi_ranks),
                                   str(args.executable), "--case", case,
                                   "--mechanism", str(args.mechanism), "--transport", str(args.transport),
                                   "--viscous", method, "--flux", flux, "--cells", str(cells),
                                   "--degree", str(degree), "--final-time", str(final_time),
                                   "--cfl", str(args.cfl / factor), "--dt-max", str(args.dt_max / factor),
                                   "--output-dt", str(final_time / args.history_points),
                                   "--profile-points", str(points), "--max-steps", str(args.max_steps),
                                   "--progress-every", str(args.progress_every), "--limiter", str(args.limiter),
                                   "--conservation-tolerance", str(args.conservation_tolerance)]
                        if case == "autoignition":
                            command += ["--pressure", str(args.auto_pressure), "--sigma", str(args.hotspot_sigma),
                                        "--phi", str(args.phi), "--nitrogen-oxygen", str(args.nitrogen_oxygen)]
                        else:
                            command += ["--shock-state", str(cj_file), "--shock-position", str(args.shock_position)]
                        run_hashes = {key: value for key, value in input_hashes.items()
                                      if case == "detonation" or key != "CJ_preparation"}
                        fingerprint = digest({"command": command, "settings": settings, "hashes": run_hashes})
                        prefix = f"{case}_{method}_{flux}_p{degree}_n{cells}_f{factor}_{fingerprint[:12]}"
                        plans.append({"settings": settings, "command": command, "fingerprint": fingerprint,
                                      "hashes": run_hashes, "prefix": prefix})
    if args.dry_run:
        for plan in plans:
            print(shlex.join(plan["command"] + ["--output", str(args.results / plan["prefix"])]))
        return 0
    args.results.mkdir(parents=True, exist_ok=True)
    from analyze import analyze
    records, missing = [], []
    exit_status = 0
    for plan in plans:
        if preparation_error and plan["settings"]["case"] == "detonation":
            records.append({"settings": plan["settings"], "directory": None, "returncode": 1,
                            "analysis": {"numerical_health": "FAIL", "measurement_status": "UNAVAILABLE",
                                         "paper_agreement": "NOT_ESTABLISHED_MODEL_VARIANT",
                                         "errors": ["CJ preparation failed: " + preparation_error]}})
            exit_status = 1
            continue
        existing = sorted(args.results.glob(plan["prefix"] + "*"))
        reusable = []
        for path in existing:
            manifest = path / "invocation.json"
            if not manifest.is_file():
                continue
            saved = json.loads(manifest.read_text())
            if saved.get("fingerprint") != plan["fingerprint"]:
                continue
            if args.analyze_existing or ((path / "summary.txt").is_file()
                                        and text_values(path / "summary.txt").get("completed") == "1"
                                        and saved.get("returncode") == 0):
                reusable.append(path)
        if (args.resume or args.analyze_existing) and reusable:
            directory = reusable[-1]
            returncode = json.loads((directory / "invocation.json").read_text()).get("returncode", 1)
            print(f"Using saved run: {directory.name}", flush=True)
        elif args.analyze_existing:
            missing.append(plan["prefix"]); exit_status = 1; continue
        else:
            directory = args.results / plan["prefix"]
            attempt = 1
            while directory.exists():
                directory = args.results / f"{plan['prefix']}_attempt{attempt:03d}"
                attempt += 1
            command = plan["command"] + ["--output", str(directory)]
            print("RUN " + shlex.join(command), flush=True)
            returncode = run_logged(command, directory, plan)
        report = analyze(directory, args.fit_left, args.fit_right, args.auto_reference, not args.no_plots)
        if returncode != 0 or report["numerical_health"] != "PASS":
            exit_status = 1
        elif not smoke and report["measurement_status"] not in ("PROPAGATION_MEASURED", "IGNITION_OBSERVED"):
            exit_status = max(exit_status, 2) if exit_status != 1 else 1
        if args.require_detonation_paper_bounds and plan["settings"]["case"] == "detonation":
            errors = report.get("detonation", {}).get("paper_signed_error_percent", {})
            bounds = {"speed_m_per_s": args.paper_speed_bound_percent,
                      "vn_pressure_Pa": args.paper_pressure_bound_percent,
                      "vn_temperature_K": args.paper_temperature_bound_percent}
            passed = (report["measurement_status"] == "PROPAGATION_MEASURED"
                      and all(key in errors and abs(errors[key]) <= bound for key, bound in bounds.items()))
            report["user_selected_paper_bound_gate"] = {"passed": passed, "bounds_percent": bounds,
                                                       "note": "Acceptance of a model variant; not exact paper reproduction."}
            if not passed:
                exit_status = 1
            (directory / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        records.append({"settings": plan["settings"], "directory": str(directory),
                        "returncode": returncode, "analysis": report})
        print(f"RESULT {directory.name}: health={report['numerical_health']} "
              f"measurement={report['measurement_status']} paper={report['paper_agreement']}", flush=True)
    summary = {"mode": args.mode, "exit_status": exit_status, "missing_saved_runs": missing,
               "CJ_preparation_error": preparation_error,
               "runs": records, "refinement": refinement_reports(records),
               "interpretation": "Smoke checks execution only. Health PASS does not certify paper agreement. "
                                 "Model variants are explicit; inspect error, front-fit and refinement diagnostics."}
    (args.results / "study_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Study report: {args.results / 'study_summary.json'}", flush=True)
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
