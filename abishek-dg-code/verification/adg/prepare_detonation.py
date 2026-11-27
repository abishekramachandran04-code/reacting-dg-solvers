"""Prepare independent ideal-gas CJ and frozen-shock data for the current model.

This tool does not modify .mech, .yaml, transport tables, or C++ solver code.
It solves mass/momentum/energy conservation plus equilibrium sonic closure,
then solves the frozen normal-shock jump at that speed. It does not integrate
the DG solver. Read README.md for the 298 K versus 300 K distinction.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import ROOT, mechanism_species, sha256


def prepare(yaml_file: Path, phase: str, mechanism_file: Path,
            pressure: float, temperature: float, destination: Path) -> dict:
    import cantera as ct
    import numpy as np
    from scipy.optimize import least_squares

    species = mechanism_species(mechanism_file)
    lower = max(s["low"] for s in species)
    upper = min(s["high"] for s in species)
    if not lower <= temperature <= upper:
        raise ValueError(f"T0={temperature:g} K is outside the unchanged solver's "
                         f"[{lower:g}, {upper:g}] K range. Paper T0=298 K is "
                         "unsupported by the supplied mechanism; use the explicitly "
                         "labelled 300 K variant or supply another valid mechanism.")
    if not math.isfinite(pressure) or pressure <= 0:
        raise ValueError("pressure must be finite and positive")
    gas = ct.Solution(str(yaml_file), phase)
    if gas.thermo_model != "ideal-gas":
        raise ValueError("CJ preparation must use the ideal-gas phase")
    if gas.species_names != [s["name"] for s in species]:
        raise ValueError("YAML and runtime mechanism species/order differ")
    # The converter records fixed molecular weights, including Ar=39.948.
    # Cantera versions can use a different default atomic weight. Infer the
    # element weights from the actual runtime species and set them explicitly
    # in memory, so the reference shock passes the C++ thermodynamic RH check.
    composition = np.array([[gas.n_atoms(k, e) for e in range(gas.n_elements)]
                            for k in range(gas.n_species)])
    weights = np.array([s["W"] * 1000 for s in species])
    atomic_weights, _, rank, _ = np.linalg.lstsq(composition, weights, rcond=None)
    if (rank != gas.n_elements or np.any(atomic_weights <= 0)
            or not np.allclose(composition @ atomic_weights, weights, rtol=1e-10, atol=1e-12)):
        raise ValueError("Runtime molecular weights do not define consistent element weights")
    source_yaml = yaml_file.read_text()
    if any(line.startswith("elements:") for line in source_yaml.splitlines()):
        raise ValueError("CJ helper expects the supplied YAML without a top-level custom elements section")
    source_yaml += "\nelements:\n" + "".join(
        f"- symbol: {name}\n  atomic-weight: {weight:.17g}\n"
        for name, weight in zip(gas.element_names, atomic_weights))
    gas = ct.Solution(yaml=source_yaml, name=phase)
    for k, s in enumerate(species):
        thermo = gas.species(k).thermo
        expected = [s["mid"], *s["nasa_high"], *s["nasa_low"]]
        if (not np.allclose(gas.molecular_weights[k] / 1000, s["W"], rtol=1e-10)
                or len(thermo.coeffs) != 15
                or not np.allclose(thermo.coeffs, expected, rtol=1e-10, atol=1e-12)
                or abs(thermo.min_temp - s["low"]) > 1e-9
                or abs(thermo.max_temp - s["high"]) > 1e-9):
            raise ValueError(f"YAML/runtime thermodynamics mismatch for {s['name']}")
    if not {"H2", "O2", "AR"}.issubset(gas.species_names):
        raise ValueError("detonation preparation requires H2/O2/AR")
    gas.TPX = temperature, pressure, {"H2": 2, "O2": 1, "AR": 7}
    rho0, h0, Y0, c0 = gas.density, gas.enthalpy_mass, gas.Y.copy(), gas.sound_speed
    upstream = [float(rho0), 0.0, temperature, *map(float, Y0)]
    sonic = ct.Solution(yaml=source_yaml, name=phase)

    def equilibrium_sound_speed(T, p, Y, epsilon=1e-4):
        # Cantera sound_speed is frozen-composition sound speed. The CJ
        # equilibrium sonic condition needs (dp/drho) at constant entropy,
        # with chemical equilibrium re-established at each perturbation.
        sonic.TPY = T, p, Y
        entropy = sonic.entropy_mass
        densities = []
        for multiplier in (1 - epsilon, 1 + epsilon):
            sonic.TPY = T, p, Y
            sonic.SP = entropy, p * multiplier
            sonic.equilibrate("SP", rtol=1e-11, max_steps=2000)
            densities.append(sonic.density)
        squared = 2 * epsilon * p / (densities[1] - densities[0])
        if not math.isfinite(squared) or squared <= 0:
            raise ValueError("nonpositive equilibrium sound-speed derivative")
        return math.sqrt(squared)

    def cj_residual(log_values):
        D, T, p = np.exp(log_values)
        gas.TPY = T, p, Y0
        gas.equilibrate("TP", rtol=1e-11, max_steps=2000)
        rho, enthalpy, Y = gas.density, gas.enthalpy_mass, gas.Y.copy()
        w = rho0 * D / rho
        ceq = equilibrium_sound_speed(T, p, Y)
        return np.array([(p + rho * w * w - pressure - rho0 * D * D)
                         / (pressure + rho0 * D * D),
                         (enthalpy + 0.5 * w * w - h0 - 0.5 * D * D) / (D * D),
                         (w * w - ceq * ceq) / (D * D)])

    bounds = (np.log([max(1.05 * c0, 500), max(temperature * 1.1, 900), pressure * 1.01]),
              np.log([3500, upper * 0.999, pressure * 200]))
    best = None
    for D, T, p_ratio in ((1610, 2300, 12), (1750, 2600, 15), (1450, 2000, 10)):
        guess = np.clip(np.log([D, T, pressure * p_ratio]),
                        bounds[0] + 1e-5, bounds[1] - 1e-5)
        candidate = least_squares(cj_residual, guess, bounds=bounds,
                                  diff_step=1e-4, max_nfev=400,
                                  ftol=1e-11, xtol=1e-11, gtol=1e-11)
        error = float(np.max(np.abs(cj_residual(candidate.x))))
        if best is None or error < best[0]:
            best = (error, candidate)
        if error < 1e-8:
            break
    error, result = best
    if error > 1e-7:
        raise RuntimeError(f"CJ nonlinear solve did not converge: residual {error:.3e}")
    D, T_eq, p_eq = map(float, np.exp(result.x))
    gas.TPY = T_eq, p_eq, Y0
    gas.equilibrate("TP", rtol=1e-11, max_steps=2000)
    rho_eq, Y_eq = float(gas.density), gas.Y.copy()
    ceq = equilibrium_sound_speed(T_eq, p_eq, Y_eq)
    # Check derivative sensitivity independently of the nonlinear-solve step.
    ceq_check = equilibrium_sound_speed(T_eq, p_eq, Y_eq, epsilon=5e-5)
    if abs(ceq_check / ceq - 1) > 1e-4 or rho_eq <= rho0:
        raise RuntimeError("CJ sonic derivative/compression check failed")

    def frozen_residual(log_values):
        T, p = np.exp(log_values)
        gas.TPY = T, p, Y0
        rho = gas.density
        w = rho0 * D / rho
        return [(p + rho * w * w - pressure - rho0 * D * D)
                / (pressure + rho0 * D * D),
                (gas.enthalpy_mass + 0.5 * w * w - h0 - 0.5 * D * D) / (D * D)]

    frozen_bounds = (np.log([temperature * 1.001, pressure * 1.001]),
                     np.log([upper * 0.999, pressure + rho0 * D * D]))
    guess = np.clip(np.log([1900, pressure * 26]),
                    frozen_bounds[0] + 1e-6, frozen_bounds[1] - 1e-6)
    shock = least_squares(frozen_residual, guess, bounds=frozen_bounds,
                         max_nfev=300, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    frozen_error = float(np.max(np.abs(frozen_residual(shock.x))))
    T_vn, p_vn = map(float, np.exp(shock.x))
    gas.TPY = T_vn, p_vn, Y0
    rho_vn = float(gas.density)
    w_vn = rho0 * D / rho_vn
    if frozen_error > 1e-8 or rho_vn <= rho0 * 1.01 or w_vn >= gas.sound_speed:
        raise RuntimeError(f"frozen normal-shock check failed: residual {frozen_error:.3e}")
    postshock = [rho_vn, D - w_vn, T_vn, *map(float, Y0)]
    metadata = {
        "format": "adg_shock_v1", "cantera_version": ct.__version__,
        "yaml": str(yaml_file.resolve()), "phase": phase,
        "yaml_sha256": sha256(yaml_file), "mechanism_sha256": sha256(mechanism_file),
        "species": gas.species_names, "molar_ratio": {"H2": 2, "O2": 1, "AR": 7},
        "runtime_atomic_weights_kg_per_kmol": dict(zip(gas.element_names, map(float, atomic_weights))),
        "upstream_temperature_K": temperature, "upstream_pressure_Pa": pressure,
        "cj_speed_m_per_s": D, "vn_pressure_Pa": p_vn, "vn_temperature_K": T_vn,
        "equilibrium_temperature_K": T_eq, "equilibrium_pressure_Pa": p_eq,
        "equilibrium_sound_speed_m_per_s": ceq,
        "equilibrium_products": list(map(float, Y_eq)),
        "cj_scaled_residual_max": error, "frozen_scaled_residual_max": frozen_error,
        "upstream": upstream, "postshock": postshock,
        "paper_targets": {"upstream_temperature_K": 298, "speed_m_per_s": 1610.0,
                          "vn_pressure_Pa": 173330.0, "vn_temperature_K": 1889.8},
        "comparison_status": "MODEL_VARIANT_NOT_EXACT_PAPER_REPRODUCTION",
        "notes": ["Current NASA7 ideal-gas thermodynamics; equilibrium CJ condition.",
                  "Current 10-species mechanism differs from paper's 9-species mechanism.",
                  "300 K default is explicit; no thermodynamic bounds were changed.",
                  "Frozen shock is initialized, not a tabulated ZND profile."]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = ["format adg_shock_v1", "species " + " ".join(gas.species_names),
            "mechanism_sha256 " + metadata["mechanism_sha256"],
            f"cj_speed_m_per_s {D:.17g}", f"vn_pressure_Pa {p_vn:.17g}",
            f"vn_temperature_K {T_vn:.17g}",
            "upstream " + " ".join(f"{x:.17g}" for x in upstream),
            "postshock " + " ".join(f"{x:.17g}" for x in postshock)]
    destination.write_text("\n".join(rows) + "\n")
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", type=Path, default=ROOT / "cases/h2o2.yaml")
    parser.add_argument("--phase", default="ohmech")
    parser.add_argument("--mechanism", type=Path, default=ROOT / "cases/h2o2.mech")
    parser.add_argument("--pressure", type=float, default=6670)
    parser.add_argument("--temperature", type=float, default=300)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "verification/results/adg/cj_state.txt")
    args = parser.parse_args()
    data = prepare(args.yaml, args.phase, args.mechanism,
                   args.pressure, args.temperature, args.output)
    print(json.dumps({k: data[k] for k in ("cj_speed_m_per_s", "vn_pressure_Pa",
                                          "vn_temperature_K", "comparison_status")}, indent=2))


if __name__ == "__main__":
    main()
