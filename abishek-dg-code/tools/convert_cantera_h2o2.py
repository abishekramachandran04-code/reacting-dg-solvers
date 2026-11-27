"""Convert Cantera's h2o2.yaml NASA7/Arrhenius mechanism to solver SI text.

Run: python3 tools/convert_cantera_h2o2.py cases/h2o2.yaml cases/h2o2.mech
Requires PyYAML for this legacy export. The runtime solver reads the adjacent Cantera YAML.
"""
import re
import shutil
import sys
from pathlib import Path

import yaml


def side_counts(side, names):
    counts = {name: 0 for name in names}
    side = side.replace("(+M)", "").replace("+ M", "")
    for term in side.split("+"):
        term = term.strip()
        if not term or term == "M":
            continue
        match = re.fullmatch(r"(?:(\d+)\s+)?([A-Za-z0-9]+)", term)
        if not match:
            raise ValueError(f"Unknown equation term: {term}")
        coefficient = int(match.group(1) or 1)
        name = match.group(2)
        if name not in counts:
            raise ValueError(f"Unknown species: {name}")
        counts[name] += coefficient
    return [counts[name] for name in names]


def rate(rate_data, order):
    # Cantera YAML units: cm, s, mol, cal/mol.
    # k_SI = k_cgs (1e-6)^(molar-order-1).
    A = float(rate_data["A"]) * (1e-6) ** (order - 1)
    b = float(rate_data["b"])
    Ea = float(rate_data["Ea"]) * 4.184
    return [A, b, Ea]


def main(source, destination):
    data = yaml.safe_load(Path(source).read_text())
    names = data["phases"][0]["species"]
    species_data = {s["name"]: s for s in data["species"]}
    atoms = {"H": 1.008, "O": 15.999, "N": 14.007, "Ar": 39.948}
    out = [
        "# cantera_yaml " + Path(destination).with_suffix(".yaml").name,
        "# Cantera h2o2.yaml (GRI-Mech 3.0 hydrogen/oxygen submechanism)",
        "# Species order: " + " ".join(names),
        "# SI: kg, m, mol, s, K, J. NASA7 includes formation enthalpy.",
    ]
    for name in names:
        s = species_data[name]
        mw = sum(atoms[element] * count for element, count in s["composition"].items()) / 1000
        tlo, tmid, thi = s["thermo"]["temperature-ranges"]
        low, high = s["thermo"]["data"]
        fields = ["species", name, mw, tlo, tmid, thi, *low, *high]
        out.append(" ".join(map(str, fields)))
    for index, reaction in enumerate(data["reactions"], 1):
        equation = reaction["equation"].split("#")[0].strip()
        reversible = "<=>" in equation
        reactants, products = equation.split("<=>" if reversible else "=>")
        r = side_counts(reactants, names)
        p = side_counts(products, names)
        elements = set().union(
            *(species_data[name]["composition"] for name in names)
        )
        for element in elements:
            reactant_atoms = sum(
                r[k] * species_data[name]["composition"].get(element, 0)
                for k, name in enumerate(names)
            )
            product_atoms = sum(
                p[k] * species_data[name]["composition"].get(element, 0)
                for k, name in enumerate(names)
            )
            if reactant_atoms != product_atoms:
                raise ValueError(f"Reaction {index} violates {element} balance")
        kind = reaction.get("type", "elementary")
        efficiencies = [
            reaction.get("efficiencies", {}).get(name, 1.0) for name in names
        ]
        if kind == "three-body":
            tag = "third_body"
            high = rate(reaction["rate-constant"], sum(r) + 1)
            extra = []
        elif kind == "falloff":
            tag = "falloff"
            high = rate(reaction["high-P-rate-constant"], sum(r))
            low = rate(reaction["low-P-rate-constant"], sum(r) + 1)
            troe = reaction["Troe"]
            extra = [
                *low, troe["A"], troe["T3"], troe["T1"], troe.get("T2", 0.0)
            ]
        else:
            tag = "reaction"
            high = rate(reaction["rate-constant"], sum(r))
            extra = []
        fields = [tag, *high, int(reversible), *extra, *r, *p]
        if kind != "elementary":
            fields.extend(efficiencies)
        out.append(f"# Reaction {index}: {equation}")
        out.append(" ".join(map(str, fields)))
    Path(destination).write_text("\n".join(out) + "\n")
    yaml_destination = Path(destination).with_suffix(".yaml")
    if Path(source).resolve() != yaml_destination.resolve():
        shutil.copyfile(source, yaml_destination)
    print(f"Wrote {len(names)} species and {len(data['reactions'])} reactions")


if __name__ == "__main__":
    main(*sys.argv[1:])
