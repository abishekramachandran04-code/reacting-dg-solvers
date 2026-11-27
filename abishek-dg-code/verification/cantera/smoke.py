#!/usr/bin/env python3
"""Five-step direct-Cantera checks only; no production benchmark is launched."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build-cantera")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    executable = args.build.resolve() / "reactive_aswin_comparison"
    mechanism = ROOT / "verification/aswin/data/aswin.mech"
    if not executable.is_file() or not mechanism.with_suffix(".yaml").is_file():
        parser.error("Build reactive_aswin_comparison and prepare the matching aswin.yaml first")
    output = args.output.resolve() if args.output else Path(tempfile.mkdtemp(
        prefix="cantera_five_steps_", dir=ROOT / "verification/results"))
    output.mkdir(parents=True, exist_ok=True)
    species = []
    for line in mechanism.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == "species":
            species.append((fields[1], float(fields[2])))
    prescribed = {"H2": .02, "H": .001, "O2": .21, "OH": .001, "O": .001,
                  "H2O": .01, "HO2": .001, "H2O2": .001, "N2": .755}
    Y = [prescribed[name] for name, _ in species]
    R = 8.31446261815324 * sum(y / weight for y, (_, weight) in zip(Y, species))
    cells, degree, length, pressure = 8, 2, .01, 101325.0

    def state(T):
        return " ".join(f"{x:.17g}" for x in [pressure / (R * T), .1, T, *Y])

    initial = output / "initial.txt"
    lines = [f"aswin_initial_v1 {cells} {degree} {len(species)} {length}",
             " ".join(name for name, _ in species), "inlet " + state(900),
             f"outlet_pressure {pressure}"]
    for cell in range(cells):
        for node in range(degree + 1):
            x = (cell + node / degree) / cells
            lines.append(f"{cell} {node} " + state(900 + 2 * math.sin(math.pi * x) ** 2))
    initial.write_text("\n".join(lines) + "\n")
    # Exactly representable times avoid an extra floating-point endpoint step.
    dt = 2.0 ** -34
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       DEAL_II_NUM_THREADS="1", OMPI_MCA_rmaps_base_oversubscribe="1")
    report = []
    variants = [("lserk2", "chemistry", "hllc", "br2"),
                ("imex", "chemistry", "hllc", "br2"),
                ("imex", "coupled", "hllc", "br2"),
                ("lserk2", "chemistry", "lf", "sipg")]
    for method, split, flux, viscous in variants:
        label = "_".join((method, split, flux, viscous))
        profiles = []
        for ranks in (1, 4):
            directory = output / f"{label}_r{ranks}"
            command = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(ranks),
                       str(executable), "--case", "2", "--mechanism", str(mechanism),
                       "--chemistry-check", str(mechanism.parent / "chemistry_check.txt"),
                       "--initial", str(initial), "--output", str(directory),
                       "--time-integrator", method, "--implicit-split", split,
                       "--fixed-dt", str(dt), "--dt-max", str(dt),
                       "--final-time", str(5 * dt), "--max-steps", "5"]
            if flux != "hllc":
                command += ["--flux", flux, "--viscous", viscous]
            run = subprocess.run(command, env=environment, cwd=ROOT,
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            (output / f"{label}_r{ranks}.log").write_text(run.stdout)
            if run.returncode:
                raise RuntimeError(f"{label} ranks={ranks} failed:\n{run.stdout[-4000:]}")
            summary = json.loads((directory / "summary.json").read_text())
            if not (summary["steps"] == 5 and summary["retries"] == 0 and
                    summary["properties_backend"] == "direct_Cantera" and
                    summary["correction"] == "aswin" and summary["mass_matrix"] == "exact_Gauss"):
                raise RuntimeError(f"Unexpected backend/defaults/step count: {directory}")
            with (directory / "final.csv").open() as stream:
                profiles.append([{key: float(value) for key, value in row.items()}
                                 for row in csv.DictReader(stream)])
        if len(profiles[0]) != len(profiles[1]):
            raise RuntimeError("MPI profile sizes differ")
        error = 0.0
        for first, second in zip(*profiles):
            for key in first:
                a, b = first[key], second[key]
                if not (math.isfinite(a) and math.isfinite(b)):
                    raise RuntimeError("Nonfinite solution")
                error = max(error, abs(a-b) / max(1.0, abs(a), abs(b)))
        if error > 2e-8:
            raise RuntimeError(f"MPI equivalence failed: {label}, {error}")
        report.append({"variant": label, "steps_per_run": 5, "ranks": [1, 4],
                       "max_scaled_difference": error})
        print(f"PASS {label}: five steps, ranks 1/4, scaled difference {error:.3e}", flush=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"RESULTS {output}", flush=True)


if __name__ == "__main__":
    main()
