#!/usr/bin/env python3
"""Short fixed-step differential regression against the existing parent 1D binary."""
import argparse
import copy
import csv
from pathlib import Path
import subprocess
import sys
import cantera as ct
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification/reference_suite"))
from common import ROOT, METHODS, environment, launch, read_case, save, sha
from compare_1d_3d import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/reactive_euler_3d")
    parser.add_argument("--one-d-binary", type=Path,
                        default=ROOT.parent / "abishek-dg-code/build-cantera/reactive_reference_benchmark")
    parser.add_argument("--output", type=Path, default=ROOT / "build/dimensional_reduction")
    parser.add_argument("--cases", default="tracer,advection")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    families = args.cases.split(",")
    if not set(families) <= {"tracer", "advection"}:
        parser.error("--cases supports tracer,advection")
    subprocess.run([sys.executable, str(ROOT / "verification/reference_suite/prepare.py")], check=True)
    advection_profile = args.output / "advection_initial.csv"
    phase = ct.Solution(str(ROOT / "cases/LiDryer.yaml"))
    phase.TPX = 900, 101325, "H2:2,O2:1,N2:3.76"
    with advection_profile.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "rho", "u", "T", "p"] + phase.species_names)
        for x in (0., .002):
            writer.writerow([x, phase.density, 180, phase.T, phase.P] + list(phase.Y))
    results = []
    for family in families:
        profile = ROOT / "verification/reference_suite/data/tracer_initial.csv" if family == "tracer" else advection_profile.resolve()
        mechanism = ROOT / "cases/tracer.yaml" if family == "tracer" else ROOT / "cases/LiDryer.yaml"
        base = read_case(ROOT / ("cases/tracer_diffusion.prm" if family == "tracer" else "cases/inert_advection.prm"))
        dt = "1e-10" if family == "tracer" else "1e-8"
        end = "3e-10" if family == "tracer" else "3e-8"
        for degree in (0, 1, 2):
            for method in METHODS:
                one, three = args.output / f"{family}_p{degree}_{method}_1d", args.output / f"{family}_p{degree}_{method}_3d"
                one.mkdir()
                explicit = method in ("lserk2", "ssprk3")
                command = [str(args.one_d_binary.resolve()), "--case", family, "--initial", str(profile),
                    "--mechanism", str(mechanism), "--output", str(one.resolve()), "--cells", "4",
                    "--degree", str(degree), "--projection", "nodal", "--correction", "aswin",
                    "--chemistry-quadrature", "gauss", "--chemistry-gauss-points", "0",
                    "--integrator", method if explicit else "imex", "--implicit-split",
                    "chemistry" if method == "imex_c" else "coupled", "--dt-mode", "fixed",
                    "--fixed-dt", dt, "--final-time", end, "--history-dt", end]
                with (one / "run.log").open("w") as log:
                    subprocess.run(command, cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT, check=True)
                case = copy.deepcopy(base)
                case["Mesh"].update(cells="4,1,1", degree=str(degree))
                if family == "advection":
                    case["Mesh"]["upper"] = ".002,.0002,.0002"
                    case["Initial"].update(velocity="180,0,0", amplitude="0.1")
                case["Time"].update(integrator=method, dt=dt, **{"final time": end})
                case.setdefault("Output", {})["every steps"] = "3"
                launch(args.binary, case, three)
                initial = compare(one / "projection_nodes.csv", three / "initial.csv", 2e-9)
                final = compare(one / "final.csv", three / "final.csv", 2e-8)
                results.append(dict(case=family, degree=degree, integrator=method, initial=initial, final=final))
                print(family, degree, method, max(final["max_scaled_errors"].values()), flush=True)
    save(args.output / "comparison.json", dict(parent_binary_sha256=sha(args.one_d_binary),
        new_binary_sha256=sha(args.binary), runs=results))


if __name__ == "__main__":
    main()
