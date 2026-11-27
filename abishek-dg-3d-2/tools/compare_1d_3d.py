#!/usr/bin/env python3
"""Compare parent 1D and extruded 3D nodal CSV output at matching x nodes."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    with Path(path).open(newline="") as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def compare(one, three, tolerance):
    reference, extruded = read(one), read(three)
    fields = [name for name in reference[0] if name in {"rho", "u", "T", "p", "rhoE"} or name.startswith("Y_")]
    if not fields:
        raise ValueError("No common physical fields")
    for field in fields:
        if field not in extruded[0]:
            raise ValueError(f"Missing 3D field: {field}")
    # Match by x and the streamwise cell index, keeping discontinuous traces
    # distinct. This tool expects Nx x 1 x 1 extrusion with matching degree.
    grouped = {}
    for row in reference:
        grouped.setdefault(int(row["cell"]), []).append(row)
    error, count = {name: 0. for name in fields}, 0
    length = max(row["x"] for row in reference) - min(row["x"] for row in reference)
    for row in extruded:
        candidates = grouped.get(int(row["cell"]), [])
        if not candidates:
            raise ValueError("Cell layout differs; use Nx x 1 x 1 for this comparison")
        nearest = min(candidates, key=lambda other: abs(other["x"] - row["x"]))
        if abs(nearest["x"]-row["x"]) > 1e-10*max(length, 1e-20):
            raise ValueError("CSV files do not have matching support nodes")
        for name in fields:
            error[name] = max(error[name], abs(row[name]-nearest[name])/max(1., abs(row[name]), abs(nearest[name])))
        count += 1
    if max(error.values()) > tolerance:
        raise AssertionError(f"Dimensional reduction mismatch: {error}")
    return dict(compared_nodes=count, max_scaled_errors=error, tolerance=tolerance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("one_dimensional", type=Path)
    parser.add_argument("three_dimensional", type=Path)
    parser.add_argument("--tolerance", type=float, default=2e-8)
    args = parser.parse_args()
    print(json.dumps(compare(args.one_dimensional, args.three_dimensional, args.tolerance), indent=2))
