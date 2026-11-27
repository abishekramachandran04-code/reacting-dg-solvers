"""Advance a compact H2/air flame with the full reacting Navier--Stokes IMEX solver.

The profile comparisons are self-convergence checks at a fixed final time.
They are not a measurement of the physical laminar burning velocity.
"""
import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "verification/results"


def integers(value: str) -> list[int]:
    answer = [int(part) for part in value.split(",")]
    if not answer or any(part < 1 for part in answer) or answer != sorted(set(answer)):
        raise argparse.ArgumentTypeError("expected strictly increasing positive integers")
    return answer


def choices(value: str, valid: set[str]) -> list[str]:
    answer = value.split(",")
    if not answer or len(set(answer)) != len(answer) or any(x not in valid for x in answer):
        raise argparse.ArgumentTypeError(f"expected comma-separated choices from {sorted(valid)}")
    return answer


def profile(path: Path) -> list[dict[str, float]]:
    with path.open(newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]
    if len(rows) != 2048:
        raise ValueError(f"{path}: expected 2048 sample points, got {len(rows)}")
    for row in rows:
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError(f"{path}: nonfinite state")
        if row["rho"] <= 0 or row["p"] <= 0 or row["T"] < 300 - 1e-9:
            raise ValueError(f"{path}: inadmissible primitive state")
        mass_fraction_sum = sum(value for key, value in row.items()
                                if key not in ("x", "rho", "u", "T", "p"))
        if abs(mass_fraction_sum - 1) > 1e-8:
            raise ValueError(f"{path}: species fractions do not sum to one")
    return rows


def rms_difference(first: list[dict[str, float]],
                   second: list[dict[str, float]], field: str) -> float:
    if len(first) != len(second):
        raise ValueError("profile lengths differ")
    if any(a["x"] != b["x"] for a, b in zip(first, second)):
        raise ValueError("profile sample coordinates differ")
    return math.sqrt(sum((a[field] - b[field]) ** 2
                         for a, b in zip(first, second)) / len(first))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpi-ranks", type=int, default=4)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--analyze-existing", action="store_true",
                        help="recheck saved profiles without rerunning implicit solves")
    parser.add_argument("--resume", action="store_true",
                        help="reuse matching saved cases and run missing cases")
    parser.add_argument("--reference", type=Path,
                        default=RESULTS / "flame_reference.csv")
    parser.add_argument("--methods", type=lambda s: choices(s, {"sipg", "br2"}))
    parser.add_argument("--fluxes", type=lambda s: choices(s, {"lf", "hllc"}))
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--spatial-cells", type=integers)
    parser.add_argument("--spatial-steps", type=int, default=8)
    parser.add_argument("--temporal-cells", type=int)
    parser.add_argument("--temporal-steps", type=integers)
    parser.add_argument("--left", type=float, default=0.0205)
    parser.add_argument("--right", type=float, default=0.0225)
    parser.add_argument("--final-time", type=float, default=2e-9)
    parser.add_argument("--limiter", type=int, choices=(0, 1), default=1)
    parser.add_argument("--finest-reference-tolerance", type=float, default=10.0,
                        help="K RMS, diagnostic profile bound at the finest mesh")
    args = parser.parse_args()
    if args.methods is None:
        args.methods = ["sipg"] if args.mode == "smoke" else ["sipg", "br2"]
    if args.fluxes is None:
        args.fluxes = ["hllc"] if args.mode == "smoke" else ["hllc", "lf"]
    if args.spatial_cells is None:
        args.spatial_cells = [16, 32] if args.mode == "smoke" else [16, 32, 64]
    if args.temporal_steps is None:
        args.temporal_steps = [4, 8] if args.mode == "smoke" else [4, 8, 16, 32]
    if args.temporal_cells is None:
        args.temporal_cells = 16 if args.mode == "smoke" else 32
    if args.mpi_ranks < 1 or min(args.spatial_cells + [args.temporal_cells]) < args.mpi_ranks or args.degree < 1 or args.spatial_steps < 1 or args.temporal_cells < 4:
        parser.error("degree, steps, and cells must be positive")
    if len(args.spatial_cells) < 2 or len(args.temporal_steps) < 2:
        parser.error("provide at least two mesh and time levels")
    if not (args.left < args.right and args.final_time > 0 and
            math.isfinite(args.final_time) and
            args.finest_reference_tolerance > 0):
        parser.error("invalid flame interval, final time, or reference tolerance")
    if not args.reference.is_file():
        parser.error(f"reference missing: {args.reference}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    executable = ROOT / "build/reactive_flame_evolved"
    measurements: dict[tuple[str, str, int, int], dict] = {}
    failed = False
    for method in args.methods:
        for flux in args.fluxes:
            cases = ([(cells, args.spatial_steps) for cells in args.spatial_cells] +
                     [(args.temporal_cells, steps) for steps in args.temporal_steps])
            for cells, steps in dict.fromkeys(cases):
                name = f"evolved_{method}_{flux}_p{args.degree}_n{cells}_s{steps}"
                csv_path = RESULTS / f"{name}.csv"
                command = ["mpirun", "--bind-to", "none", "-np", str(args.mpi_ranks),
                           str(executable), str(ROOT / "cases/h2o2.mech"),
                           str(ROOT / "cases/h2o2.transport"), str(args.reference),
                           method, flux, str(cells), str(args.degree),
                           str(args.left), str(args.right), str(args.final_time),
                           str(steps), str(csv_path), str(args.limiter)]
                log_path = RESULTS / f"{name}.log"
                if args.analyze_existing or (args.resume and log_path.is_file()
                                             and csv_path.is_file()):
                    if not log_path.is_file():
                        print(f"RESULT {name} FAIL saved log missing", flush=True)
                        failed = True
                        continue
                    output = log_path.read_text()
                else:
                    run = subprocess.run(command, cwd=ROOT, text=True,
                                         capture_output=True, check=False)
                    output = run.stdout + run.stderr
                    log_path.write_text(output)
                    if run.returncode:
                        print(f"RESULT {name} FAIL {run.stderr.strip()}", flush=True)
                        failed = True
                        continue
                try:
                    line = output.strip().splitlines()[0]
                    metrics = dict(part.split("=", 1) for part in line.split())
                    metrics = {key: value if key in ("method", "flux") else float(value)
                               for key, value in metrics.items()}
                    rows = profile(csv_path)
                    if (metrics["method"] != method or metrics["flux"] != flux or
                        metrics["cells"] != cells or metrics["degree"] != args.degree or
                        metrics["steps"] != steps or metrics["limiter"] != args.limiter or
                        abs(metrics["final_time_s"] - args.final_time) > 1e-15 or
                        abs(rows[0]["x"] - (args.left +
                            0.5 * (args.right - args.left) / 2048)) > 1e-12):
                        raise ValueError("saved run does not match requested configuration")
                    if metrics["T_change_rms_K"] <= 0.01:
                        raise ValueError("flame did not measurably evolve")
                    if metrics["chemistry_activity"] <= 0 or metrics["diffusion_activity"] <= 0:
                        raise ValueError("chemistry or diffusion inactive")
                except (ValueError, KeyError, IndexError, OSError) as error:
                    print(f"RESULT {name} FAIL {error}", flush=True)
                    failed = True
                    continue
                measurements[(method, flux, cells, steps)] = (metrics, rows)
                print(line, flush=True)

    for method in args.methods:
        for flux in args.fluxes:
            spatial = [measurements.get((method, flux, n, args.spatial_steps))
                       for n in args.spatial_cells]
            temporal = [measurements.get((method, flux, args.temporal_cells, s))
                        for s in args.temporal_steps]
            if any(item is None for item in spatial + temporal):
                failed = True
                continue
            space_errors = []
            for n1, n2, a, b in zip(args.spatial_cells[:-1],
                                     args.spatial_cells[1:], spatial[:-1], spatial[1:]):
                T = rms_difference(a[1], b[1], "T")
                Y = rms_difference(a[1], b[1], "H2O")
                space_errors.append(T)
                print(f"spatial_pair method={method} flux={flux} cells={n1}->{n2} "
                      f"T_rms_K={T:.9g} H2O_rms={Y:.9g}", flush=True)
            time_errors = []
            for s1, s2, a, b in zip(args.temporal_steps[:-1],
                                     args.temporal_steps[1:], temporal[:-1], temporal[1:]):
                T = rms_difference(a[1], b[1], "T")
                Y = rms_difference(a[1], b[1], "H2O")
                time_errors.append(T)
                print(f"temporal_pair method={method} flux={flux} steps={s1}->{s2} "
                      f"T_rms_K={T:.9g} H2O_rms={Y:.9g}", flush=True)
            if args.mode == "full":
                spatial_pass = True
                temporal_pass = True
                if len(space_errors) >= 2:
                    ratio = space_errors[-2] / max(space_errors[-1], 1e-300)
                    print(f"spatial_last_pair_order method={method} flux={flux} "
                          f"observed={math.log2(ratio):.9g}", flush=True)
                    if space_errors[-1] >= space_errors[-2]:
                        print(f"RESULT {method}_{flux} FAIL spatial difference did not shrink",
                              flush=True)
                        spatial_pass = False
                if len(time_errors) >= 2:
                    ratio = time_errors[-2] / max(time_errors[-1], 1e-300)
                    print(f"temporal_last_pair_order method={method} flux={flux} "
                          f"observed={math.log2(ratio):.9g}", flush=True)
                    for earlier, later in zip(time_errors[:-1], time_errors[1:]):
                        if later >= earlier:
                            print(f"RESULT {method}_{flux} FAIL temporal difference "
                                  f"grew from {earlier:.9g} to {later:.9g} K",
                                  flush=True)
                            temporal_pass = False
                finest = spatial[-1][0]["T_reference_rms_K"]
                if finest > args.finest_reference_tolerance:
                    print(f"RESULT {method}_{flux} FAIL finest reference T RMS "
                          f"{finest:.9g} K exceeds {args.finest_reference_tolerance:.9g} K",
                          flush=True)
                    spatial_pass = False
                print(f"RESULT {method}_{flux}_spatial "
                      f"{'PASS' if spatial_pass else 'FAIL'}", flush=True)
                print(f"RESULT {method}_{flux}_temporal "
                      f"{'PASS' if temporal_pass else 'FAIL'}", flush=True)
                failed = failed or not spatial_pass or not temporal_pass
    print(f"RESULT evolved_flame_{args.mode} {'FAIL' if failed else 'PASS'}", flush=True)
    print("This is short-time coupled evolution and self-convergence; it does not "
          "establish a converged laminar burning velocity.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
