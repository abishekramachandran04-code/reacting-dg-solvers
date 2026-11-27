"""Export the actual Aswin Cantera mechanism; do not substitute h2o2.yaml."""
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import numpy as np
import cantera as ct

ROOT = Path(__file__).resolve().parents[2]
ASWIN = ROOT.parent / "aswin-dg-code/dg-dealii-parallel"


def rate_fields(rate, order):
    # Cantera C++/Python rates use kmol; the production solver uses mol.
    return [rate.pre_exponential_factor * 1000.0 ** (1 - order),
            rate.temperature_exponent, rate.activation_energy / 1000.0]


def prepare(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    source = ASWIN / "mech/h2_sandiego.yaml"
    gas = ct.Solution(str(source), "gas")
    # Runtime properties use this complete mechanism, not the exported values.
    shutil.copyfile(source, destination / "aswin.yaml")
    expected = ["H2", "H", "O2", "OH", "O", "H2O", "HO2", "H2O2", "N2"]
    if gas.species_names != expected or gas.n_reactions != 21:
        raise ValueError("The supplied Aswin mechanism is not the expected 9 species / 21 reactions")
    rows = ["# cantera_yaml aswin.yaml",
            "# Exact Cantera export of Aswin mech/h2_sandiego.yaml",
            "# SI molar units: kg, m, mol, s, K, J; formation energies included"]
    for k, s in enumerate(gas.species()):
        coeff = s.thermo.coeffs
        if s.thermo.__class__.__name__ != "NasaPoly2" or len(coeff) != 15:
            raise ValueError(f"Unsupported thermodynamics for {s.name}")
        values = [gas.molecular_weights[k] / 1000, s.thermo.min_temp,
                  coeff[0], s.thermo.max_temp, *coeff[8:15], *coeff[1:8]]
        rows.append("species " + s.name + " " + " ".join(f"{v:.17g}" for v in values))
    for reaction in gas.reactions():
        reactants = [reaction.reactants.get(s, 0) for s in expected]
        products = [reaction.products.get(s, 0) for s in expected]
        if reaction.orders or any(v != int(v) for v in reactants + products):
            raise ValueError(f"Unsupported reaction orders: {reaction.equation}")
        order = sum(reactants)
        third = reaction.third_body
        efficiencies = ([] if third is None else
                        [third.efficiencies.get(s, third.default_efficiency) for s in expected])
        if isinstance(reaction.rate, ct.TroeRate):
            tag = "falloff"
            troe = list(reaction.rate.falloff_coeffs)
            if len(troe) == 3:
                troe.append(0.0)
            values = [*rate_fields(reaction.rate.high_rate, order), int(reaction.reversible),
                      *rate_fields(reaction.rate.low_rate, order + 1), *troe]
        elif isinstance(reaction.rate, ct.ArrheniusRate):
            tag = "reaction" if third is None else "third_body"
            values = [*rate_fields(reaction.rate, order + (third is not None)),
                      int(reaction.reversible)]
        else:
            raise ValueError(f"Unsupported kinetics: {reaction.equation}")
        rows.extend(["# " + reaction.equation,
                     tag + " " + " ".join(f"{v:.17g}" for v in
                                             [*values, *reactants, *products, *efficiencies])])
    (destination / "aswin.mech").write_text("\n".join(rows) + "\n")
    spec = importlib.util.spec_from_file_location("export_transport", ROOT / "tools/export_cantera_transport.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.export(str(source), str(destination / "aswin.transport"), 321)

    # Independent Cantera states include all pathways, both NASA branches,
    # third-body reactions and falloff; the C++ driver checks their sources.
    check = [f"chemistry_check_v1 {gas.n_species} 8", " ".join(expected)]
    for temperature in (400.0, 900.0, 1200.0, 2500.0):
        for pressure in (ct.one_atm, 8 * ct.one_atm):
            gas.TPX = temperature, pressure, np.arange(1, gas.n_species + 1)
            values = [gas.density, temperature, pressure, gas.int_energy_mass,
                      *gas.Y, *(gas.net_production_rates * gas.molecular_weights)]
            check.append(" ".join(f"{v:.17g}" for v in values))
    (destination / "chemistry_check.txt").write_text("\n".join(check) + "\n")
    manifest = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "cantera_version": ct.__version__, "species": expected, "reactions": 21,
                "transport_rows": 321}
    (destination / "mechanism.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Prepared Aswin chemistry: 9 species, 21 reactions", flush=True)
    return manifest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "verification/aswin/data")
    prepare(parser.parse_args().output)
