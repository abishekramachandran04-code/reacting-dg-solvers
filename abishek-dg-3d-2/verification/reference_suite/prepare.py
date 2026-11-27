#!/usr/bin/env python3
"""Check pinned assets and generate an equal-property two-species tracer input."""
import csv
import json
from pathlib import Path
import cantera as ct
import numpy as np
from common import ROOT, save, sha


def main():
    data = ROOT / "verification/reference_suite/data"
    provenance = json.loads((data / "provenance.json").read_text(encoding="utf-8-sig"))
    for name, digest in provenance["files"].items():
        if sha(data / name) != digest:
            raise ValueError(f"Changed pinned reference: {name}")
    mechanism = ROOT / "cases/LiDryer.yaml"
    expected = json.loads((ROOT / "baseline_provenance.json").read_text(encoding="utf-8-sig"))["mechanism_sha256"]
    if sha(mechanism) != expected:
        raise ValueError("Campaign mechanism hash mismatch")
    source = ct.Solution(str(mechanism))
    species = []
    for name in ("N2A", "N2B"):
        values = dict(source.species("N2").input_data)
        values["name"] = name
        species.append(ct.Species.from_dict(values))
    gas = ct.Solution(thermo="ideal-gas", kinetics="gas", species=species, reactions=[], transport_model="mixture-averaged")
    target = ROOT / "cases/tracer.yaml"
    gas.write_yaml(str(target), header=False)
    with (data / "tracer_initial.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "rho", "u", "T", "p", "N2A", "N2B"))
        for x in np.linspace(0, 1e-4, 513):
            y = .5 + .1 * np.sin(2 * np.pi * x / 1e-4)
            gas.TPY = 900, 101325, [y, 1-y]
            writer.writerow((x, gas.density, 0, gas.T, gas.P, y, 1-y))
    save(data / "tracer_provenance.json", dict(cantera=ct.__version__, mechanism_sha256=sha(target),
        initial_sha256=sha(data / "tracer_initial.csv"), source_mechanism_sha256=expected))
    print("Pinned inputs verified; tracer mechanism/profile generated.")


if __name__ == "__main__":
    main()
