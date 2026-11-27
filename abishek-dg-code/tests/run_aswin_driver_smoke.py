"""One-step serial/MPI checks of the new comparison driver; no benchmark runs."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cantera as ct

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification/aswin"))
from prepare import ASWIN, prepare
from run_comparison import lobatto


def fields(path):
    with path.open() as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def main():
    directory = Path(tempfile.mkdtemp(prefix="driver_", dir=ROOT / "verification/aswin"))
    prepare(directory / "data")
    gas = ct.Solution(str(ASWIN / "mech/h2_sandiego.yaml"), "gas")
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", DEAL_II_NUM_THREADS="1")
    results = []
    for case in (0, 1, 2):
        path = directory / f"initial_{case}.txt"
        gas.TPX = 400, ct.one_atm, "H2:1,O2:1,N2:3.76"
        inlet = [gas.density, 0, gas.T, *gas.Y]
        lines = [f"aswin_initial_v1 8 2 9 0.1", " ".join(gas.species_names),
                 "inlet " + " ".join(map(str, inlet)), f"outlet_pressure {ct.one_atm}"]
        for cell in range(8):
            for node, xi in enumerate(lobatto(2)):
                x = (cell + xi) * 0.1 / 8
                pulse = math.exp(-500 * ((x - 0.05) / 0.1) ** 2)
                if case == 0:
                    gas.TPX = 1000, ct.one_atm, "H2:1,O2:1,N2:3.76"
                    velocity = 0
                elif case == 1:
                    gas.TPX = 300 + pulse, ct.one_atm * (1 + 0.003 * pulse), "N2:1"
                    velocity = pulse
                else:
                    gas.TPX = 400 + 3 * pulse, ct.one_atm, "H2:1,O2:1,N2:3.76"
                    velocity = 0.02 * pulse
                values = [gas.density, velocity, gas.T, *gas.Y]
                lines.append(f"{cell} {node} " + " ".join(f"{v:.17g}" for v in values))
        path.write_text("\n".join(lines) + "\n")
        for flux in ("lf", "hllc"):
            for method in ("sipg", "br2"):
                runs = []
                for ranks in (1, 4):
                    output = directory / f"c{case}_{flux}_{method}_r{ranks}"
                    command = ["mpirun", "--bind-to", "none", "-np", str(ranks),
                        str(ROOT / "build/reactive_aswin_comparison"), "--case", str(case),
                        "--initial", str(path), "--mechanism", str(directory / "data/aswin.mech"),
                        "--transport", str(directory / "data/aswin.transport"),
                        "--chemistry-check", str(directory / "data/chemistry_check.txt"),
                        "--flux", flux, "--viscous", method, "--final-time", "1e-12",
                        "--dt-max", "1e-12", "--output", str(output)]
                    result = subprocess.run(command, cwd=ROOT, env=environment,
                                            capture_output=True, text=True, timeout=60)
                    (directory / (output.name + ".log")).write_text(result.stdout + result.stderr)
                    if result.returncode:
                        raise RuntimeError(result.stdout + result.stderr)
                    summary = json.loads((output / "summary.json").read_text())
                    if summary["steps"] != 1 or summary["final_time"] != 1e-12:
                        raise AssertionError("Smoke must finish in exactly one step")
                    runs.append(fields(output / "final.csv"))
                error = 0.0
                temperature_error = 0.0
                if len(runs[0]) != len(runs[1]):
                    raise AssertionError("Global profile size differs across rank counts")
                for a, b in zip(*runs):
                    for key in a:
                        error = max(error, abs(a[key] - b[key]) / max(1.0, abs(a[key])))
                    temperature_error = max(temperature_error, abs(a["T"] - b["T"]))
                if error > 1e-9 or temperature_error > 1e-6:
                    raise AssertionError(f"Serial/MPI mismatch: {case} {flux} {method}: {error}")
                results.append({"case": case, "flux": flux, "viscous": method,
                                "scaled_error": error, "temperature_error_K": temperature_error})
                print(f"PASS case={case} {flux}/{method} serial vs MPI4 error={error:.3g}", flush=True)
    (ROOT / "verification/aswin/driver-smoke.json").write_text(json.dumps(
        {"directory": str(directory), "results": results}, indent=2) + "\n")
    print(f"Passed {len(results)} one-step serial/MPI comparisons; {directory}")


if __name__ == "__main__":
    main()
