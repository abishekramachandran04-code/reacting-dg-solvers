#!/usr/bin/env python3
"""Prepare fresh/products and CJ-shock initial states; never solves a flame."""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPECIES = ["O2", "H2", "H2O", "O", "H", "OH", "HO2", "H2O2", "AR"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def build_mechanism(directory):
    import cantera as ct
    from ruamel.yaml import YAML
    yaml = YAML(typ="safe")
    source = HERE / "mechanism/species.yaml"
    data = yaml.load(source.read_text())
    species = {s["name"]: copy.deepcopy(s) for s in data["species"]}
    # Monatomic Ar has identical, constant NASA cp/R=2.5 in both intervals.
    # Extending ONLY this interval admits the paper's 298 K initial state
    # without modifying any coefficient or extrapolating a fitted cp curve.
    ar = species["AR"]["thermo"]
    if not (ar["data"][0] == ar["data"][1] and ar["data"][0][:5] == [2.5, 0, 0, 0, 0]):
        raise ValueError("Argon is not the expected constant monatomic polynomial")
    ar["temperature-ranges"][0] = 200.0
    reactions = []
    active = False
    for raw in (HERE / "mechanism/westbrook1982.inp").read_text().splitlines():
        line = raw.split("!", 1)[0].strip()
        if line == "REACTIONS":
            active = True
            continue
        if not active or not line:
            continue
        if line == "END":
            break
        if "=>" in line:
            equation, A, b, Ea = line.rsplit(None, 3)
            row = {"equation": equation, "rate-constant": {"A": float(A), "b": float(b), "Ea": float(Ea)}}
            if re.search(r"\bM\b", equation):
                row["type"] = "three-body"
            reactions.append(row)
        else:
            reactions[-1]["efficiencies"] = {name: float(number) for name, number in
                re.findall(r"(\w+)\s*/\s*([^/]+)\s*/", line)}
    if len(reactions) != 34:
        raise ValueError("Expected 34 one-way Westbrook entries")
    document = {
        "description": "Westbrook 1982 H2/O2/Ar kinetics from Deiterding's published Chemkin listing. "
                       "34 one-way reactions, 17 explicit reverse pairs. Species thermo/transport "
                       "from the supplied Aswin-WENO data; exact identity to Lv-Ihme's data is unverified. "
                       "Only monatomic Ar's lower range is continued from 300 to 200 K, without coefficient changes.",
        "units": {"length": "cm", "time": "s", "quantity": "mol", "activation-energy": "cal/mol"},
        "phases": [{"name": "gas", "thermo": "ideal-gas", "elements": ["H", "O", "Ar"],
                    "species": SPECIES, "kinetics": "gas", "transport": "mixture-averaged",
                    "state": {"T": 300.0, "P": "1 atm"}}],
        "species": [species[name] for name in SPECIES], "reactions": reactions}
    stream = io.StringIO()
    yaml.default_flow_style = False
    yaml.dump(document, stream)
    path = directory / "westbrook1982.yaml"
    path.write_text(stream.getvalue())
    gas = ct.Solution(str(path))
    if gas.n_species != 9 or gas.n_reactions != 34 or gas.species_names != SPECIES:
        raise ValueError("Westbrook mechanism shape/order mismatch")
    for index in range(0, 34, 2):
        first, second = gas.reaction(index), gas.reaction(index + 1)
        if first.reversible or second.reversible or first.reactants != second.products or first.products != second.reactants:
            raise ValueError("Explicit reverse-pair bookkeeping is incorrect")
    metadata = {
        "kinetics_source": "https://rdeiterding.website/detsim/node_mech.html",
        "kinetics_reference": "Westbrook, Combustion and Flame 46 (1982) 191-210",
        "chemkin_sha256": digest(HERE / "mechanism/westbrook1982.inp"),
        "species_source_sha256": digest(source), "yaml_sha256": digest(path),
        "cantera_version": ct.__version__, "species": SPECIES, "one_way_reactions": 34,
        "explicit_forward_reverse_pairs": 17,
        "dependent_species": "AR", "thermo_transport_identity_to_paper": "UNVERIFIED",
        "argon_interval_continuation": "300 -> 200 K, identical constant monatomic NASA coefficients",
        "differences_corrected_from_supplied_local_reaction_list": [
            "OH+O2 -> HO2+O: Ea=56160 cal/mol, not the local 56610",
            "All 12 three-body entries use O2 efficiency 0.4 and H2O efficiency 6.5"]}
    save(directory / "mechanism.json", metadata)
    print("MECHANISM 9 species; 34 one-way entries / 17 reverse pairs; dependent AR", flush=True)
    return path, metadata


def write_profile(path, names, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "rho", "u", "T", "p", *names])
        writer.writerows(rows)


def premixed(mechanism, directory, config, smoke=False):
    """Prepare the stated fresh/products initial condition. No FreeFlame solve."""
    import cantera as ct
    gas = ct.Solution(str(mechanism))
    phi, dilution = config["phi"], config["argon_mole_fraction"]
    composition = {"H2": 2*phi, "O2": 1,
                   "AR": dilution/(1-dilution)*(2*phi+1)}
    T0, p0, length = (config[k] for k in ("temperature_K", "pressure_Pa", "length_m"))
    gas.TPX = T0, p0, composition
    fresh = [float(gas.density), 0.0, T0, *map(float, gas.Y)]
    gas.equilibrate("HP", rtol=1e-11, max_steps=3000)
    burned = [float(gas.density), 0.0, float(gas.T), *map(float, gas.Y)]
    path = directory / "premixed_step.csv"
    write_profile(path, gas.species_names,
                  [[0, fresh[0], 0, fresh[2], p0, *fresh[3:]],
                   [length, burned[0], 0, burned[2], p0, *burned[3:]]])
    metadata = {
        "case": "premixed", "paper_case": 8, "smoke_only": smoke,
        "comparison_target": "ihme_published_dg",
        "reference_available": True, "initialization_available": True,
        "mechanism_sha256": digest(mechanism), "reference_sha256": digest(path),
        "fresh": fresh, "burned_equilibrium": burned, "pressure_Pa": p0,
        "initial_front_m": config["front_initial_m"],
        "front_temperature_K": config["front_temperature_K"],
        "phi": phi, "argon_mole_fraction": dilution, "mole_ratio": composition,
        "initialization": "fresh mixture left, HP-equilibrium products right",
        "initial_velocity_note": "Both initially at rest is an explicit implementation choice; the paper explicitly gives zero inlet velocity but not a complete initial velocity field.",
        "cantera_use": "Property/source/transport evaluation and algebraic HP equilibrium only; no FreeFlame reference or time-dependent reactor calculation.",
        "paper_reference": "Bundled PDF-extracted DG curves and filled symbols in paper/",
        "thermo_transport_identity_to_paper": "UNVERIFIED"}
    save(directory / "premixed.json", metadata)
    print("PREMIXED fresh/products initialization; target=Ihme published DG; no FreeFlame solve", flush=True)


def detonation(mechanism, directory, config, smoke=False):
    import cantera as ct
    import numpy as np
    from scipy.optimize import least_squares
    gas = ct.Solution(str(mechanism))
    sonic = ct.Solution(str(mechanism))
    T0, p0 = config["temperature_K"], config["pressure_Pa"]
    gas.TPX = T0, p0, config["mole_ratio"]
    rho0, h0, Y0, c0 = gas.density, gas.enthalpy_mass, gas.Y.copy(), gas.sound_speed
    upper = min(s.thermo.max_temp for s in gas.species())

    def equilibrium_sound(T, p, Y):
        sonic.TPY = T, p, Y
        entropy = sonic.entropy_mass
        densities = []
        epsilon = 1e-4
        for factor in (1-epsilon, 1+epsilon):
            sonic.TPY = T, p, Y
            sonic.SP = entropy, p*factor
            sonic.equilibrate("SP", rtol=1e-10, max_steps=2000)
            densities.append(sonic.density)
        return float(np.sqrt(2*epsilon*p/(densities[1]-densities[0])))

    def residual(log_values):
        D, T, p = np.exp(log_values)
        gas.TPY = T, p, Y0
        gas.equilibrate("TP", rtol=1e-10, max_steps=2000)
        w = rho0*D/gas.density
        ceq = equilibrium_sound(T, p, gas.Y)
        return [(p+gas.density*w*w-p0-rho0*D*D)/(p0+rho0*D*D),
                (gas.enthalpy_mass+.5*w*w-h0-.5*D*D)/(D*D), (w*w-ceq*ceq)/(D*D)]

    if smoke:
        D = config["paper_targets"]["speed_m_per_s"]
        cj_residual = None
    else:
        bounds = (np.log([max(500,1.05*c0),900,p0*1.01]), np.log([3000,upper*.999,p0*200]))
        candidates = []
        for guess in ([1630,2800,p0*14], [1750,2500,p0*16], [1500,2300,p0*12]):
            result = least_squares(residual, np.log(guess), bounds=bounds, diff_step=1e-4,
                                   max_nfev=300, ftol=1e-10, xtol=1e-10, gtol=1e-10)
            candidates.append((float(np.max(np.abs(residual(result.x)))), result))
            if candidates[-1][0] < 1e-8:
                break
        cj_residual, solution = min(candidates, key=lambda item: item[0])
        if cj_residual > 1e-7:
            raise RuntimeError(f"CJ nonlinear solve failed: scaled residual {cj_residual}")
        D = float(np.exp(solution.x[0]))

    def frozen(log_values):
        T, p = np.exp(log_values)
        gas.TPY = T, p, Y0
        w = rho0*D/gas.density
        return [(p+gas.density*w*w-p0-rho0*D*D)/(p0+rho0*D*D),
                (gas.enthalpy_mass+.5*w*w-h0-.5*D*D)/(D*D)]

    bounds = (np.log([T0*1.001,p0*1.001]), np.log([upper*.999,p0+rho0*D*D]))
    shock = least_squares(frozen, np.log([1926,p0*26]), bounds=bounds,
                          ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=200)
    error = float(np.max(np.abs(frozen(shock.x))))
    if error > 1e-8:
        raise RuntimeError(f"Frozen RH preparation failed: {error}")
    Tvn, pvn = map(float, np.exp(shock.x))
    gas.TPY = Tvn, pvn, Y0
    rho_vn = float(gas.density)
    if rho_vn <= rho0:
        raise RuntimeError("Frozen shock converged to the uncompressed branch")
    upstream = [float(rho0),0.0,T0,*map(float,Y0)]
    postshock = [rho_vn,float(D-rho0*D/rho_vn),Tvn,*map(float,Y0)]
    length = config["length_m"]
    write_profile(directory / "detonation_initial.csv", SPECIES,
                  [[0,postshock[0],postshock[1],Tvn,pvn,*postshock[3:]],
                   [length,upstream[0],0,T0,p0,*upstream[3:]]])
    metadata = {"case": "detonation", "paper_case": 6, "smoke_only": smoke,
                "mechanism_sha256": digest(mechanism),
                "reference_sha256": digest(directory / "detonation_initial.csv"),
                "reference_available": not smoke, "upstream": upstream, "postshock": postshock,
                "upstream_pressure_Pa": p0, "cj_speed_m_per_s": D,
                "von_neumann_pressure_Pa": pvn, "von_neumann_temperature_K": Tvn,
                "cj_scaled_residual": cj_residual, "frozen_RH_scaled_residual": error,
                "initial_front_m": config["front_initial_m"], "paper_targets": config["paper_targets"],
                "reference_definition": "equilibrium RH/sonic CJ and frozen RH shock; not a ZND species profile",
                "kinetic_equilibrium_note": "Explicit forward/reverse rate fits need not exactly satisfy NASA detailed balance; report current-model references separately from paper measurements.",
                "thermo_transport_identity_to_paper": "UNVERIFIED"}
    save(directory / "detonation.json", metadata)
    print(f"DETONATION D={D:.9g} m/s p_vN={pvn:.9g} Pa T_vN={Tvn:.9g} K RH={error:.3e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("mechanism","premixed","detonation","both"), default="both")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Tiny setup checks; prescribed-speed shock; never validation runs")
    args = parser.parse_args()
    directory = (args.data or HERE / ("data_smoke" if args.smoke else "data")).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads((HERE / "cases.json").read_text())
    mechanism, metadata = build_mechanism(directory)
    save(directory / "cases.json", config)
    for name, function in (("premixed",premixed),("detonation",detonation)):
        if args.case in (name,"both"):
            function(mechanism, directory, config[name], args.smoke)
    print(f"PREPARED {directory}", flush=True)


if __name__ == "__main__":
    main()
