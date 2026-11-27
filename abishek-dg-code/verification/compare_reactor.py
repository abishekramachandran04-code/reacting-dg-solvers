"""Compare the solver's uniform periodic reactor to Cantera at constant volume."""
import csv
import subprocess
import sys
from pathlib import Path

import cantera as ct


def main(root: Path) -> int:
    case = root / "cases/uniform_reactor.prm"
    subprocess.run([str(root / "build/reactive_euler_1d"), str(case)], check=True)
    files = sorted((root / "cases/output").glob("reactor_*.csv"),
                   key=lambda path: int(path.stem.split("_")[-1]))
    if not files:
        raise RuntimeError("reactor CSV output missing")
    with files[0].open(newline="") as stream:
        initial = next(csv.DictReader(stream))
    with files[-1].open(newline="") as stream:
        final = next(csv.DictReader(stream))
    gas = ct.Solution(str(root / "cases/h2o2.yaml"))
    ns = gas.n_species
    fractions = [float(initial[f"Y{k}"]) for k in range(ns)]
    gas.TDY = float(initial["T"]), float(initial["rho"]), fractions
    reactor = ct.IdealGasReactor(gas, energy="on", volume=1, clone=False)
    network = ct.ReactorNet([reactor])
    t = float(final["time"])
    network.advance(t)
    calculated = [float(final[f"Y{k}"]) for k in range(ns)]
    t_err = abs(float(final["T"]) - reactor.T)
    y_err = max(abs(a - b) for a, b in zip(calculated, reactor.Y))
    delta_t = abs(reactor.T - float(initial["T"]))
    delta_y = max(abs(a - b) for a, b in zip(reactor.Y, fractions))
    print(f"reactor time={t:.9g} cantera_T={reactor.T:.9g} "
          f"solver_T={float(final['T']):.9g} T_error={t_err:.9g} "
          f"max_Y_error={y_err:.9g} reference_delta_T={delta_t:.9g} "
          f"reference_max_delta_Y={delta_y:.9g}")
    if t_err > max(0.1, 0.05 * delta_t) or y_err > max(1e-5, 0.05 * delta_y):
        print("RESULT cantera_reactor FAIL")
        return 1
    print("RESULT cantera_reactor PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parents[1]))
