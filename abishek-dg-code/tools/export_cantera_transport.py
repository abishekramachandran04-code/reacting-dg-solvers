"""Export SI gas-transport tables from a Cantera YAML mechanism.

Usage: python tools/export_cantera_transport.py cases/h2o2.yaml cases/h2o2.transport
The runtime solver reads the text table and does not depend on Cantera.
"""
import math
import sys
from pathlib import Path

import cantera as ct


def export(source: str, destination: str, points: int = 161) -> None:
    gas = ct.Solution(source, transport_model="mixture-averaged")
    names = gas.species_names
    lo = max(spec.thermo.min_temp for spec in gas.species())
    hi = min(spec.thermo.max_temp for spec in gas.species())
    pressure = ct.one_atm
    rows = [
        "# Cantera mixture-averaged transport, SI units",
        "# T[K], mu_k[Pa s], lambda_k[W/(m K)], binary D_ij[m^2/s] at reference pressure",
        f"transport_table {len(names)} {points} {pressure:.17g}",
        "species " + " ".join(names),
    ]
    equal = [1.0 / len(names)] * len(names)
    for index in range(points):
        temperature = math.exp(
            math.log(lo) + index * (math.log(hi) - math.log(lo)) / (points - 1)
        )
        gas.TPX = temperature, pressure, equal
        viscosities = gas.species_viscosities.copy()
        binary = gas.binary_diff_coeffs.copy()
        conductivities = []
        for k in range(len(names)):
            gas.TPX = temperature, pressure, {names[k]: 1.0}
            conductivities.append(gas.thermal_conductivity)
        values = [temperature, *viscosities, *conductivities]
        values.extend(binary[k, j] for k in range(len(names)) for j in range(k + 1, len(names)))
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError(f"Invalid transport value at T={temperature}")
        rows.append(" ".join(f"{value:.17g}" for value in values))
    Path(destination).write_text("\n".join(rows) + "\n")
    print(f"Wrote {points} transport rows for {len(names)} species")


if __name__ == "__main__":
    export(*sys.argv[1:])
