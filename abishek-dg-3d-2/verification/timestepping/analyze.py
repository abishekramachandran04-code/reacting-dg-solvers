#!/usr/bin/env python3
"""Report self-convergence between consecutive temporal refinements."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_suite"))
from common import METHODS, rows, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    jobs = json.loads((args.folder / "runs.json").read_text())
    report = []
    for method in METHODS:
        group = sorted((j for j in jobs if j["integrator"] == method), key=lambda j: j["level"])
        differences = []
        for a, b in zip(group, group[1:]):
            x, y = rows(Path(a["folder"]) / "final.csv"), rows(Path(b["folder"]) / "final.csv")
            if len(x) != len(y):
                raise ValueError("Refinement meshes differ")
            error = max(abs(u[k]-v[k])/max(1., abs(u[k]), abs(v[k])) for u, v in zip(x, y)
                        for k in u if k in {"rho", "rhou", "rhov", "rhow", "rhoE"} or k.startswith("rhoY_"))
            differences.append(error)
        orders = [math.log(a/b, 2) if a > 0 and b > 0 else None for a, b in zip(differences, differences[1:])]
        report.append(dict(integrator=method, successive_max_scaled_differences=differences, observed_orders=orders))
    save(args.folder / "convergence.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
