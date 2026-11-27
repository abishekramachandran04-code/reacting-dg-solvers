"""Check interpolation accuracy of an exported table against Cantera."""
import math
import sys
from pathlib import Path

import cantera as ct


def check(yaml_file: str, table_file: str) -> None:
    gas = ct.Solution(yaml_file, transport_model="mixture-averaged")
    lines = [
        line for line in Path(table_file).read_text().splitlines()
        if line and not line.startswith("#")
    ]
    header = lines[0].split()
    species = lines[1].split()[1:]
    count = int(header[2])
    pressure = float(header[3])
    if species != gas.species_names or len(lines) != count + 2:
        raise ValueError("Transport table species or row count mismatch")
    rows = [list(map(float, line.split())) for line in lines[2:]]
    n = len(species)
    worst = {"viscosity": 0.0, "conductivity": 0.0, "binary_diffusion": 0.0}
    for index in range(0, count - 1, 2):
        lo, hi = rows[index], rows[index + 1]
        T = math.sqrt(lo[0] * hi[0])
        theta = (math.log(T) - math.log(lo[0])) / (
            math.log(hi[0]) - math.log(lo[0])
        )
        interpolate = lambda a, b: math.exp(
            (1 - theta) * math.log(a) + theta * math.log(b)
        )
        gas.TPX = T, pressure, [1 / n] * n
        pure_mu = gas.species_viscosities
        binary = gas.binary_diff_coeffs
        for k in range(n):
            fitted = interpolate(lo[1 + k], hi[1 + k])
            worst["viscosity"] = max(
                worst["viscosity"], abs(fitted / pure_mu[k] - 1)
            )
        offset = 1 + 2 * n
        for k in range(n):
            for j in range(k + 1, n):
                fitted = interpolate(lo[offset], hi[offset])
                worst["binary_diffusion"] = max(
                    worst["binary_diffusion"], abs(fitted / binary[k, j] - 1)
                )
                offset += 1
        for k in range(n):
            gas.TPX = T, pressure, {species[k]: 1}
            fitted = interpolate(lo[1 + n + k], hi[1 + n + k])
            worst["conductivity"] = max(
                worst["conductivity"],
                abs(fitted / gas.thermal_conductivity - 1),
            )
    for name, error in worst.items():
        print(f"{name}: max relative midpoint error {error:.6g}")
        if error > 0.005:
            raise ValueError(f"{name} table interpolation exceeds 0.5%")


if __name__ == "__main__":
    check(*sys.argv[1:])
