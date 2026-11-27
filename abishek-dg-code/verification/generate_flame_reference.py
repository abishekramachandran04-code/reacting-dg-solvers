"""Solve a freely propagating H2/air flame in Cantera and save its profile."""
import csv
from pathlib import Path

import cantera as ct


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    gas = ct.Solution(str(root / "cases/h2o2.yaml"))
    gas.TP = 300, ct.one_atm
    gas.set_equivalence_ratio(1.0, "H2", "O2:1,N2:3.76")
    flame = ct.FreeFlame(gas, width=0.03)
    flame.transport_model = "mixture-averaged"
    flame.set_refine_criteria(ratio=3, slope=0.06, curve=0.12)
    flame.solve(loglevel=0, auto=True)
    output = root / "verification/results/flame_reference.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "rho", "u", "T", "p"] + gas.species_names)
        for i, x in enumerate(flame.grid):
            writer.writerow([x, flame.density[i], flame.velocity[i],
                             flame.T[i], flame.P] +
                            [flame.Y[k, i] for k in range(gas.n_species)])
    print(f"flame grid_points={len(flame.grid)} "
          f"burning_velocity={flame.velocity[0]:.9g} m/s "
          f"peak_T={max(flame.T):.9g} K file={output}")
    print("RESULT cantera_flame_reference PASS")


if __name__ == "__main__":
    main()
