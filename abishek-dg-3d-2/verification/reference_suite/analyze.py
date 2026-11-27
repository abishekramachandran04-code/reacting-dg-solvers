#!/usr/bin/env python3
"""Validate outputs and report inventory drift without assuming closed boundaries."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from common import rows, save


def analyze(folder):
    folder = Path(folder)
    status = json.loads((folder / "status.json").read_text())
    if not status["completed"]:
        raise ValueError("Incomplete solver run")
    history, state = rows(folder / "history.csv"), rows(folder / "final.csv")
    # Inactive explicit restrictions (and fixed-step estimates) are unbounded.
    # Only those named diagnostic columns may contain positive infinity.
    unbounded = {"dt_advection", "dt_diffusion", "dt_chemistry", "dt_combined"}
    if (not history or not state
            or any(not math.isfinite(v) for r in state for v in r.values())
            or any(not math.isfinite(v) and not (k in unbounded and v == math.inf)
                   for r in history for k, v in r.items())):
        raise ValueError("Empty or nonfinite result")
    fractions = [key for key in state[0] if key.startswith("Y_")]
    minimum = min(row[key] for row in state for key in fractions)
    if minimum < -1e-10 or any(abs(sum(row[k] for k in fractions)-1) > 1e-9 for row in state):
        raise ValueError("Invalid output composition")
    if any(row["rho"] <= 0 or row["T"] <= 0 or row["p"] <= 0 for row in state):
        raise ValueError("Invalid thermodynamic output")
    master = ET.parse(folder / "final.pvtu")
    for piece in master.findall(".//Piece"):
        tree = ET.parse(folder / piece.attrib["Source"])
        item = tree.find(".//Piece")
        np, nc = int(item.attrib["NumberOfPoints"]), int(item.attrib["NumberOfCells"])
        points = item.find("Points/DataArray").text.split()
        if len(points) != 3*np:
            raise ValueError("Invalid VTU point count")
        for array in item.findall("PointData/DataArray"):
            values = [float(x) for x in array.text.split()]
            if len(values) != np or not all(map(math.isfinite, values)):
                raise ValueError("Invalid VTU field")
        arrays = {a.attrib["Name"]: a.text.split() for a in item.findall("Cells/DataArray")}
        if len(arrays["connectivity"]) != 8*nc or len(arrays["types"]) != nc:
            raise ValueError("Invalid VTU connectivity")
    initial, final = history[0], history[-1]
    drift = {key: ((final[key]-initial[key])/abs(initial[key]) if abs(initial[key]) > 1e-25 else None)
             for key in initial if key.startswith("integral_")}
    result = dict(completed=True, steps=status["steps"], minimum_mass_fraction=minimum,
        inventory_relative_change=drift,
        inventory_absolute_change={key: final[key]-initial[key] for key in drift},
        max_temperature=max(r["T_max"] for r in history),
        newton_iterations=sum(r["newton_iterations"] for r in history),
        gmres_iterations=sum(r["gmres_iterations"] for r in history),
        jacobian_products=sum(r["jacobian_products"] for r in history))
    save(folder / "analysis.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(analyze(parser.parse_args().folder), indent=2))
