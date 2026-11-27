"""Compare unchanged Aswin with selectable corrections, spatial schemes and time integrators."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import cantera as ct
import numpy as np
from prepare import ASWIN, ROOT, prepare

CASES = {"acoustic": 1, "autoignition": 0, "premixed": 2}
VARIANTS = [(f, v) for f in ("lf", "hllc") for v in ("sipg", "br2")]


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def launch(command, directory, log):
    print("\nRUN " + " ".join(map(str, command)), flush=True)
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       DEAL_II_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    started = time.monotonic()
    with log.open("w") as stream:
        process = subprocess.Popen(list(map(str, command)), cwd=directory, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, start_new_session=True)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            code = process.wait()
        except KeyboardInterrupt:
            import signal
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()
            raise
    if code:
        raise RuntimeError(f"Run returned {code}; see {log}")
    return time.monotonic() - started


def lobatto(degree):
    if degree == 1:
        return np.array([0.0, 1.0])
    if degree == 2:
        return np.array([0.0, 0.5, 1.0])
    return np.array([0.0, (1 - 1 / math.sqrt(5)) / 2,
                     (1 + 1 / math.sqrt(5)) / 2, 1.0])


def merge_reference(directory, iteration, gas, ranks, cells, degree, length):
    fields = {"rho": "density", "u": "velocity", "p": "pressure", "T": "temperature"}
    fields.update({"Y_" + s: "y" + s.lower() for s in gas.species_names})
    expected = np.unique(np.concatenate([(j + lobatto(degree)) * length / cells
                                        for j in range(cells)]))
    sums = {name: np.zeros(expected.size) for name in fields}
    counts = {name: np.zeros(expected.size, dtype=int) for name in fields}
    for name, stem in fields.items():
        for rank in range(ranks):
            path = directory / "soln" / f"{stem}_{iteration}_{rank}.out"
            rows = np.loadtxt(path, ndmin=2)
            if rows.shape[1] != 2 or not np.isfinite(rows).all():
                raise ValueError(f"Nonfinite or malformed Aswin output: {path}")
            for x, value in rows:
                index = int(np.argmin(np.abs(expected - x)))
                if abs(expected[index] - x) > 2e-8 * length:
                    raise ValueError(f"Aswin output node {x} does not belong to the common mesh")
                sums[name][index] += value
                counts[name][index] += 1
        if np.any(counts[name] == 0):
            raise ValueError(f"Missing Aswin output nodes for {name}")
    result = {name: sums[name] / counts[name] for name in fields}
    result["x"] = expected
    Y = np.column_stack([result["Y_" + s] for s in gas.species_names])
    if Y.min() < -1e-12 or np.max(np.abs(Y.sum(axis=1) - 1)) > 2e-7:
        raise ValueError("Aswin species output violates positivity or closure")
    Y = np.maximum(Y, 0)
    Y /= Y.sum(axis=1)[:, None]
    for k, s in enumerate(gas.species_names):
        result["Y_" + s] = Y[:, k]
    result["rhoE"] = np.zeros(expected.size)
    for i in range(expected.size):
        gas.TDY = result["T"][i], result["rho"][i], Y[i]
        result["rhoE"][i] = result["rho"][i] * (gas.int_energy_mass + 0.5 * result["u"][i] ** 2)
    return result


def write_profile(path, profile, physical_time):
    fields = ["x", "time", "rho", "u", "T", "p", "rhoE"]
    fields.extend(k for k in profile if k.startswith("Y_"))
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i in range(len(profile["x"])):
            writer.writerow([physical_time if key == "time" else profile[key][i] for key in fields])


def raw_profile(path):
    with path.open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty profile: {path}")
    arrays = {k: np.array([float(row[k]) for row in rows]) for k in fields}
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise ValueError(f"Nonfinite profile: {path}")
    return arrays


def read_profile(path):
    arrays = raw_profile(path)
    # Averaged errors are retained, but separate diagnostics retain face jumps.
    x, inverse = np.unique(arrays["x"], return_inverse=True)
    counts = np.bincount(inverse)
    return {k: (x if k == "x" else np.bincount(inverse, weights=v) / counts)
            for k, v in arrays.items()}


def pressure_trace_diagnostics(path, reference):
    actual = raw_profile(path)
    x, p = actual["x"], actual["p"]
    tolerance = 1e-12 * max(1.0, float(np.ptp(x)))
    pairs = np.flatnonzero(np.abs(np.diff(x)) < tolerance)
    jumps = np.abs(p[pairs + 1] - p[pairs])
    largest = int(np.argmax(jumps)) if jumps.size else 0
    return {"max_face_jump_Pa": float(np.max(jumps)) if jumps.size else 0.0,
            "max_face_jump_x_m": float(x[pairs[largest]]) if jumps.size else None,
            "unaveraged_reference_Linf_Pa": float(np.max(np.abs(
                p - np.interp(x, reference["x"], reference["p"]))))}


def write_initial(path, profile, gas, cells, degree, length):
    flame = np.genfromtxt(ASWIN / "run-ne16-np384-o2-flag/adiabatic_flame.csv",
                         delimiter=",", names=True)
    first = flame[0]
    gas.TDX = float(first["T"]), float(first["D"]), [float(first["X_" + s]) for s in gas.species_names]
    inlet = [gas.density, 0.0, gas.T, *gas.Y]
    pressure = gas.P
    with path.open("w") as out:
        out.write(f"aswin_initial_v1 {cells} {degree} {gas.n_species} {length:.17g}\n")
        out.write(" ".join(gas.species_names) + "\n")
        out.write("inlet " + " ".join(f"{v:.17g}" for v in inlet) + "\n")
        out.write(f"outlet_pressure {pressure:.17g}\n")
        for j in range(cells):
            for q, xi in enumerate(lobatto(degree)):
                x = (j + xi) * length / cells
                values = [np.interp(x, profile["x"], profile[k])
                          for k in ["rho", "u", "T", *("Y_" + s for s in gas.species_names)]]
                out.write(f"{j} {q} " + " ".join(f"{v:.17g}" for v in values) + "\n")


def metrics(reference, actual):
    result = {}
    x = reference["x"]
    for name, expected in reference.items():
        if name in ("x", "time"):
            continue
        values = np.interp(x, actual["x"], actual[name])
        difference = values - expected
        result[name] = {"L1": float(np.mean(np.abs(difference))),
                        "L2": float(np.sqrt(np.mean(difference ** 2))),
                        "Linf": float(np.max(np.abs(difference))),
                        "relative_L2": float(np.linalg.norm(difference) / max(np.linalg.norm(expected), 1e-30)),
                        "scaled_Linf": float(np.max(np.abs(difference)) / max(1.0, np.max(np.abs(expected))))}
    return result


def plots(directory, initial, reference, variants, final_time):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, name in zip(axes.flat, ("T", "p", "rho", "u")):
        ax.plot(initial["x"], initial[name], ":", color="0.6", label="Initial")
        ax.plot(reference["x"], reference[name], "k-", linewidth=2, label="Aswin LF / explicit RK2")
        for label, values in variants.items():
            ax.plot(values["x"], values[name], "--", label=label)
        ax.set(xlabel="x [m]", ylabel={"T": "T [K]", "p": "p [Pa]", "rho": "density [kg/m³]", "u": "u [m/s]"}[name])
        ax.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"{directory.name}, t = {final_time:g} s")
    fig.savefig(directory / "flow_comparison.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, name in zip(axes, ("Y_H2", "Y_OH", "Y_H2O")):
        ax.plot(reference["x"], reference[name], "k-", linewidth=2, label="Aswin")
        for label, values in variants.items():
            ax.plot(values["x"], values[name], "--", label=label)
        ax.set(xlabel="x [m]", ylabel=name)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.savefig(directory / "species_comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="acoustic,autoignition,premixed")
    parser.add_argument("--corrections", default="aswin",
                        help="Comma-separated modes: aswin, conservative; species retains the previous repair")
    parser.add_argument("--mpi-ranks", type=int, default=4)
    parser.add_argument("--schemes", default="hllc_br2",
                        help="Comma-separated lf_sipg,lf_br2,hllc_sipg,hllc_br2; or all")
    parser.add_argument("--degree", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--length", type=float, default=0.1)
    parser.add_argument("--cfl", type=float, default=0.15)
    parser.add_argument("--time-integrators", "--time-integrator", default="imex",
                        help="Comma-separated imex,lserk2,lserk3,lserk4; default retains IMEX")
    parser.add_argument("--chemistry-cfl", type=float, default=0.5)
    parser.add_argument("--implicit-splits", "--implicit-split", default="chemistry",
                        help="Comma-separated chemistry,coupled; chemistry makes transport explicit")
    parser.add_argument("--diffusion-cfl", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=1000000)
    parser.add_argument("--aswin-dt", type=float, default=1e-9,
                        help="Aswin's fixed explicit timestep, unchanged from supplied input")
    parser.add_argument("--dt-max", type=float, default=1e100, help="Optional cap on our solver step")
    parser.add_argument("--fixed-dt", type=float, default=0,
                        help="Our fixed timestep in seconds; positive values skip all timestep estimates and step retries")
    parser.add_argument("--mass-matrix", choices=("exact", "lobatto"), default="exact",
                        help="Evolution mass: exact Gauss or Aswin-style nodal Gauss-Lobatto; initialization stays identical")
    parser.add_argument("--limiter", type=int, choices=(0, 1), default=0,
                        help="WENO switch; positivity stays on. Default off because reference has no WENO")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--aswin-executable", type=Path, default=ROOT / "build-aswin/aswin_reference")
    parser.add_argument("--executable", type=Path, default=ROOT / "build/reactive_aswin_comparison")
    for name, cells, duration in (("acoustic", 64, 1e-5), ("autoignition", 64, 1e-6), ("premixed", 256, 1e-7)):
        parser.add_argument("--" + name + "-cells", type=int, default=cells)
        parser.add_argument("--" + name + "-time", type=float, default=duration)
    args = parser.parse_args()
    schemes = VARIANTS if args.schemes == "all" else [tuple(s.split("_")) for s in args.schemes.split(",")]
    if not schemes or len(set(schemes)) != len(schemes) or any(s not in VARIANTS for s in schemes):
        parser.error("schemes must be distinct lf_sipg,lf_br2,hllc_sipg,hllc_br2; or all")
    if (args.resume or args.analyze_only) and args.output is None:
        parser.error("--resume and --analyze-only require the existing --output directory")
    cases = args.cases.split(",")
    corrections = args.corrections.split(",")
    splits = args.implicit_splits.split(",")
    methods = args.time_integrators.split(",")
    if (not methods or len(set(methods)) != len(methods) or
            any(m not in ("imex", "lserk2", "lserk3", "lserk4") for m in methods)):
        parser.error("--time-integrators must contain distinct imex, lserk2, lserk3 or lserk4")
    modes = [(m, s) for m in methods for s in (splits if m == "imex" else ["none"])]
    if (not splits or len(set(splits)) != len(splits) or
            any(s not in ("chemistry", "coupled") for s in splits)):
        parser.error("--implicit-splits must contain distinct chemistry or coupled modes")
    if not 0 < args.diffusion_cfl <= 1 or args.max_steps < 1:
        parser.error("diffusion CFL must be in (0,1] and max-steps positive")
    if not 0 < args.chemistry_cfl <= 1:
        parser.error("chemistry CFL must be in (0,1]")
    if (not corrections or len(set(corrections)) != len(corrections) or
            any(c not in ("aswin", "conservative", "species") for c in corrections)):
        parser.error("--corrections must contain distinct aswin, conservative or species modes")
    if not cases or len(set(cases)) != len(cases) or any(c not in CASES for c in cases):
        parser.error("--cases must contain distinct acoustic, autoignition or premixed names")
    if args.mpi_ranks < 2 or not 0 < args.cfl <= 0.2 or not math.isfinite(args.cfl):
        parser.error("Use at least two MPI ranks (Aswin cannot use one) and CFL in (0, 0.2]")
    if any(not math.isfinite(x) or x <= 0 for x in (args.length, args.aswin_dt, args.dt_max)):
        parser.error("Lengths and timestep caps must be positive and finite")
    if not math.isfinite(args.fixed_dt) or args.fixed_dt < 0 or args.fixed_dt > args.dt_max:
        parser.error("fixed-dt must be finite, nonnegative and no larger than dt-max; zero retains automatic steps")
    for name in cases:
        cells, duration = getattr(args, name + "_cells"), getattr(args, name + "_time")
        if cells < args.mpi_ranks or cells % args.mpi_ranks or not math.isfinite(duration) or duration <= 0:
            parser.error("Each global cell count must be divisible by ranks; final times must be positive")
    output = (args.output or ROOT / "verification/results/aswin_comparison" /
              datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    if output.exists() and not (args.resume or args.analyze_only):
        parser.error("Output exists; choose another directory or use --resume")
    output.mkdir(parents=True, exist_ok=True)
    print(f"OUTPUT {output}", flush=True)
    data = output / "data"
    if not args.analyze_only:
        prepare(data)
    if args.prepare_only:
        return 0
    if not args.analyze_only:
        for executable in (args.aswin_executable, args.executable):
            if not executable.is_file():
                parser.error(f"Executable missing: {executable}. Run verification/aswin/run_all.sh first")
    gas = ct.Solution(str(ASWIN / "mech/h2_sandiego.yaml"), "gas")
    manifest = {"degree": args.degree, "length": args.length, "mpi_ranks": args.mpi_ranks,
                "properties_backend": "direct_Cantera", "schemes": ["_".join(s) for s in schemes],
                "cfl_imex": args.cfl, "aswin_dt": args.aswin_dt, "imex_dt_max": args.dt_max,
                "WENO": bool(args.limiter), "corrections": corrections,
                "implicit_splits": splits, "diffusion_cfl": args.diffusion_cfl,
                "time_integrators": methods, "chemistry_cfl": args.chemistry_cfl,
                "timestep_policy": "fixed" if args.fixed_dt else "automatic",
                "fixed_dt": args.fixed_dt or None,
                "max_steps": args.max_steps,
                "correction_quadrature": {c: ("nodal_Gauss_Lobatto" if c == "aswin" else "overintegrated_Gauss")
                                          for c in corrections},
                "mass_matrix": "exact_Gauss" if args.mass_matrix == "exact" else "nodal_Gauss_Lobatto",
                "projection_mass_matrix": "exact_Gauss", "cases": {},
                "reference_source_sha256": hashlib.sha256((ASWIN / "src/reacting-parallel.cc").read_bytes()).hexdigest(),
                "comparison_kind": "coarse cross-code diagnostics; not a proof of convergence"}
    fingerprint = hashlib.sha256()
    for path in sorted([*(ROOT / "include").glob("*.h"), *(ROOT / "source").glob("*.cc"),
                        ROOT / "verification/aswin/ComparisonRunner.cc"]):
        fingerprint.update(str(path.relative_to(ROOT)).encode())
        fingerprint.update(path.read_bytes())
    manifest["solver_source_sha256"] = fingerprint.hexdigest()
    manifest["chemistry"] = json.loads((data / "mechanism.json").read_text())
    manifest["flame_csv_sha256"] = hashlib.sha256(
        (ASWIN / "run-ne16-np384-o2-flag/adiabatic_flame.csv").read_bytes()).hexdigest()
    source = (ASWIN / "src/reacting-parallel.cc").read_text()
    width_uninitialized = "velocity_stiff" in source and not re.search(r"\blength\s*=", source)
    if width_uninitialized and "acoustic" in cases:
        print("REFERENCE WARNING: acoustic Gaussian uses an uninitialized length member; no acoustic accuracy verdict will be issued.", flush=True)
    manifest["cases"] = {name: {"cells": getattr(args, name + "_cells"),
        "final_time": getattr(args, name + "_time"), "case_id": CASES[name],
        "reference_width_uninitialized": width_uninitialized and CASES[name] == 1} for name in cases}
    manifest_file = output / "manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError("Resume configuration differs from the stored manifest; use a fresh output directory")
    save(manifest_file, manifest)
    for name in cases:
        directory = output / name
        directory.mkdir(exist_ok=True)
        cells, duration, case_id = getattr(args, name + "_cells"), getattr(args, name + "_time"), CASES[name]
        settings = {"cells": cells, "final_time": duration, "case_id": case_id,
                    "reference_width_uninitialized": width_uninitialized and case_id == 1}
        settings_path = directory / "settings.json"
        if settings_path.exists():
            if json.loads(settings_path.read_text()) != settings:
                raise ValueError("Resume settings differ; select a fresh --output directory")
        else:
            save(settings_path, settings)
        report = {"case": name, "settings": settings, "variants": {}, "errors": []}
        aswin_run = directory / "aswin"
        aswin_run.mkdir(exist_ok=True)
        reference_status = aswin_run / "complete.json"
        try:
            if not args.analyze_only and not (args.resume and reference_status.exists()):
                (aswin_run / "soln").mkdir(exist_ok=True)
                shutil.copyfile(ASWIN / "mech/h2_sandiego.yaml", aswin_run / "mechanism.yaml")
                shutil.copyfile(ASWIN / "run-ne16-np384-o2-flag/adiabatic_flame.csv", aswin_run / "adiabatic_flame.csv")
                inputs = [cells // args.mpi_ranks, args.degree, 2, args.aswin_dt, duration,
                          max(1, int(math.ceil(duration / args.aswin_dt)) + 1), case_id, args.length, 0, "mechanism.yaml"]
                (aswin_run / "input.in").write_text("\n".join(str(x) for x in inputs) + "\n")
                wall = launch(["mpirun", "--bind-to", "none", "-np", args.mpi_ranks,
                               args.aswin_executable.resolve()], aswin_run, aswin_run / "run.log")
                iterations = sorted({int(p.name.split("_")[1]) for p in (aswin_run / "soln").glob("density_*_0.out")})
                if len(iterations) < 2:
                    raise ValueError("Aswin did not produce a final snapshot")
                final_iteration = iterations[-1]
                save(reference_status, {"iteration": final_iteration, "final_time": duration, "wall_seconds": wall})
            status = json.loads(reference_status.read_text())
            initial = merge_reference(aswin_run, 0, gas, args.mpi_ranks, cells, args.degree, args.length)
            reference = merge_reference(aswin_run, status["iteration"], gas, args.mpi_ranks, cells, args.degree, args.length)
            write_profile(aswin_run / "initial.csv", initial, 0)
            write_profile(aswin_run / "final.csv", reference, duration)
            initial_file = directory / "initial.txt"
            write_initial(initial_file, initial, gas, cells, args.degree, args.length)
            report["reference"] = status
            report["reference_T_change_Linf_K"] = float(np.max(np.abs(reference["T"] - initial["T"])))
            report["reference_u_peak_initial"] = float(np.max(np.abs(initial["u"])))
            report["accuracy_verdict"] = ("unavailable: uninitialized reference pulse width" if settings["reference_width_uninitialized"]
                                          else "diagnostic differences only; assess refinement before declaring correctness")
        except (RuntimeError, ValueError, OSError) as error:
            report["errors"].append("Reference failed: " + str(error))
            print(f"CASE {name} REFERENCE FAILED: {error}", flush=True)
            save(directory / "comparison.json", report)
            continue
        final_profiles = {}
        for method, split, correction, flux, viscous in ((m, s, c, f, v) for m, s in modes for c in corrections for f, v in schemes):
            base_label = correction + "_" + flux + "_" + viscous
            if methods == ["imex"]:
                label = (split + "_" if len(splits) > 1 else "") + base_label
            else:
                label = (method + ("_" + split if method == "imex" else "")) + "_" + base_label
            run = directory / label
            try:
                if not args.analyze_only and not (args.resume and (run / "summary.json").exists()):
                    if run.exists():
                        # Preserve failed outputs before rerunning; never delete results.
                        backup = run.with_name(label + "_failed_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                        run.rename(backup)
                    run.mkdir()
                    command = ["mpirun", "--bind-to", "none", "-np", args.mpi_ranks, args.executable.resolve(),
                               "--case", case_id, "--mechanism", data / "aswin.mech", "--transport", data / "aswin.transport",
                               "--chemistry-check", data / "chemistry_check.txt", "--initial", initial_file,
                               "--output", run, "--flux", flux, "--viscous", viscous, "--correction", correction,
                               "--mass-matrix", args.mass_matrix,
                               "--time-integrator", method, "--implicit-split", split if method == "imex" else "chemistry",
                               "--diffusion-cfl", args.diffusion_cfl, "--chemistry-cfl", args.chemistry_cfl,
                               "--max-steps", args.max_steps,
                               "--fixed-dt", args.fixed_dt,
                               "--final-time", duration, "--cfl", args.cfl, "--dt-max", args.dt_max, "--limiter", args.limiter]
                    process_wall = launch(command, ROOT, run / "run.log")
                    save(run / "timing.json", {"process_wall_seconds": process_wall})
                summary = json.loads((run / "summary.json").read_text())
                if args.fixed_dt and (summary.get("timestep_policy") != "fixed" or
                                      summary.get("fixed_dt") != args.fixed_dt or
                                      summary.get("chemistry_limit_seconds") != 0 or summary.get("retries") != 0):
                    raise ValueError("Fixed-timestep run used a different policy, estimated chemistry or reduced a step")
                if args.fixed_dt == args.aswin_dt and summary["steps"] != status["iteration"]:
                    raise ValueError("Matching fixed timesteps produced different step counts")
                timing_path = run / "timing.json"
                process_wall = (json.loads(timing_path.read_text())["process_wall_seconds"]
                                if timing_path.exists() else None)
                actual_initial, actual = read_profile(run / "initial.csv"), read_profile(run / "final.csv")
                initial_errors = metrics(initial, actual_initial)
                final_errors = metrics(reference, actual)
                report["variants"][label] = {"summary": summary, "initial": initial_errors, "final": final_errors,
                    "correction": correction, "implicit_split": split, "time_integrator": method,
                    "flux": flux, "viscous": viscous,
                    "process_wall_seconds": process_wall,
                    "pressure_traces_initial": pressure_trace_diagnostics(run / "initial.csv", initial),
                    "pressure_traces_final": pressure_trace_diagnostics(run / "final.csv", reference),
                    "initial_matched": all(v["scaled_Linf"] < 1e-6 for v in initial_errors.values())}
                report["variants"][label]["comparison_eligible"] = (
                    report["variants"][label]["initial_matched"] and
                    not settings["reference_width_uninitialized"])
                for field in ("p", "T", "u"):
                    expected_change = reference[field] - initial[field]
                    actual_change = np.interp(initial["x"], actual["x"], actual[field]) - np.interp(
                        initial["x"], actual_initial["x"], actual_initial[field])
                    report["variants"][label][field + "_change_RMS_error"] = float(
                        np.sqrt(np.mean((actual_change - expected_change) ** 2)))
                if not report["variants"][label]["initial_matched"]:
                    print(f"INITIAL MISMATCH {name} {label}: inspect initial errors before interpreting final differences", flush=True)
                final_profiles[method + " " + split + " " + correction + ": " + flux.upper() + "/" + viscous.upper()] = actual
                print(f"COMPARE {name} {label}: T_Linf={final_errors['T']['Linf']:.6g} K "
                      f"p_Linf={final_errors['p']['Linf']:.6g} Pa "
                      f"initial_T_Linf={initial_errors['T']['Linf']:.6g} K "
                      f"initial_p_Linf={initial_errors['p']['Linf']:.6g} Pa "
                      f"initial_matched={report['variants'][label]['initial_matched']}", flush=True)
            except (RuntimeError, ValueError, OSError) as error:
                report["errors"].append(label + ": " + str(error))
                print(f"RUN {name} {label} FAILED: {error}", flush=True)
        timing_rows = [{"variant": "Aswin reference", "process_wall_seconds": status["wall_seconds"],
                        "solver_reported_wall_seconds": None, "step_wall_seconds": None,
                        "steps": status["iteration"], "timestep_policy": "fixed",
                        "fixed_dt": args.aswin_dt, "chemistry_limit_seconds": 0,
                        "speedup_vs_aswin": 1.0, "speedup_vs_coupled": None,
                        "step_speedup_vs_coupled": None, "speedup_vs_imex_chemistry": None,
                        "step_speedup_vs_imex_chemistry": None}]
        totals = re.findall(r"^Total:\s*([0-9.eE+-]+)",
                            (aswin_run / "run.log").read_text(), flags=re.MULTILINE)
        if totals:
            timing_rows[0]["solver_reported_wall_seconds"] = float(totals[-1])
        for label, values in report["variants"].items():
            wall = values["process_wall_seconds"]
            control_entry = next(((key, v) for key, v in report["variants"].items()
                            if v["implicit_split"] == "coupled" and
                            all(v[k] == values[k] for k in ("correction", "flux", "viscous"))), None)
            control = control_entry[1] if control_entry else None
            chemistry_entry = next(((key, v) for key, v in report["variants"].items()
                                    if v["time_integrator"] == "imex" and v["implicit_split"] == "chemistry" and
                                    all(v[k] == values[k] for k in ("correction", "flux", "viscous"))), None)
            chemistry_control = chemistry_entry[1] if chemistry_entry else None
            step_wall = values["summary"].get("step_wall_seconds")
            control_wall = control["process_wall_seconds"] if control else None
            control_steps = control["summary"].get("step_wall_seconds") if control else None
            chemical_wall = chemistry_control["process_wall_seconds"] if chemistry_control else None
            chemical_steps = chemistry_control["summary"].get("step_wall_seconds") if chemistry_control else None
            timing_rows.append({"variant": label, "process_wall_seconds": wall,
                                "solver_reported_wall_seconds": values["summary"]["wall_seconds"],
                                "step_wall_seconds": step_wall,
                                "steps": values["summary"]["steps"],
                                "timestep_policy": values["summary"].get("timestep_policy", "automatic"),
                                "fixed_dt": values["summary"].get("fixed_dt"),
                                "chemistry_limit_seconds": values["summary"].get("chemistry_limit_seconds", 0),
                                "speedup_vs_aswin": status["wall_seconds"] / wall if wall else None,
                                "speedup_vs_coupled": control_wall / wall if control_wall and wall else None,
                                "step_speedup_vs_coupled": control_steps / step_wall if control_steps and step_wall else None,
                                "speedup_vs_imex_chemistry": chemical_wall / wall if chemical_wall and wall else None,
                                "step_speedup_vs_imex_chemistry": chemical_steps / step_wall if chemical_steps and step_wall else None})
            if control and values["implicit_split"] == "chemistry":
                control_label = control_entry[0]
                values["difference_vs_coupled"] = metrics(read_profile(directory / control_label / "final.csv"),
                                                        read_profile(directory / label / "final.csv"))
            if chemistry_entry and values["time_integrator"] != "imex":
                values["difference_vs_imex_chemistry"] = metrics(
                    read_profile(directory / chemistry_entry[0] / "final.csv"),
                    read_profile(directory / label / "final.csv"))
        report["timing"] = {"comparison_scope": "Wall clock around each mpirun process: startup, initialization, solve and output; excludes builds, preparation and plotting",
                            "solver_timer_note": "Solver-reported timers have different boundaries and are diagnostic only; speedup uses matching process timers",
                            "matching_fixed_timestep": bool(args.fixed_dt and args.fixed_dt == args.aswin_dt),
                            "runs": timing_rows}
        save(directory / "timing.json", report["timing"])
        with (directory / "timing.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(timing_rows[0]))
            writer.writeheader()
            writer.writerows(timing_rows)
        print(f"\nWALL CLOCK COMPARISON {name} (includes startup and output; excludes build/plots)", flush=True)
        for row in timing_rows:
            wall, speedup = row["process_wall_seconds"], row["speedup_vs_aswin"]
            if wall is not None:
                print(f"{row['variant']:30s} {wall:10.4f} s   speedup vs Aswin: {speedup:.3f}x", flush=True)
            else:
                print(f"{row['variant']:30s} timing unavailable for older saved run", flush=True)
        save(directory / "comparison.json", report)
        with (directory / "comparison.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["variant", "field", "L1", "L2", "Linf", "relative_L2", "initial_scaled_Linf"])
            for label, values in report["variants"].items():
                for field, error in values["final"].items():
                    writer.writerow([label, field, error["L1"], error["L2"], error["Linf"],
                                     error["relative_L2"], values["initial"][field]["scaled_Linf"]])
        if final_profiles:
            try:
                plots(directory, initial, reference, final_profiles, duration)
            except ImportError:
                print("Plots skipped: matplotlib is not installed", flush=True)
    reports = [json.loads((output / name / "comparison.json").read_text()) for name in cases]
    save(output / "comparison.json", reports)
    failed = any(report["errors"] for report in reports)
    print(f"\nCompleted execution {'with failures' if failed else 'without runtime failures'}. Results: {output}", flush=True)
    print("Execution completion is not a numerical correctness verdict.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
