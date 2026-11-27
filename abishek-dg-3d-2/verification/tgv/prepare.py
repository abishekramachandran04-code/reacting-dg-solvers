#!/usr/bin/env python3
"""Prepare reproducible, dimensional SSPRK3 Taylor-Green laptop cases."""
import csv
import json
import math
from pathlib import Path
import sys
import cantera as ct
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "verification/reference_suite"))
from common import save, sha, write_case

REFERENCES = [
    dict(id="how_tgv1600", authors="K. Hillewaert and C. Carton de Wiart",
         title="DNS of the Taylor-Green vortex at Re=1600",
         url="https://how5.cenaero.be/sites/how5.cenaero.be/files/BS1_TaylorGreenVortexRe1600_0.pdf",
         used_for="Periodic velocity/pressure fields, Re=1600, low-Mach reference M=0.1."),
    dict(id="lusher_sandham2021", authors="D. J. Lusher and N. D. Sandham", year=2021,
         title="Assessment of Low-Dissipative Shock-Capturing Schemes for the Compressible Taylor-Green Vortex",
         doi="10.2514/1.J059672", url="https://doi.org/10.2514/1.J059672",
         used_for="Compressible TGV benchmark family. M=0.5 is our smooth subsonic laptop choice."),
    dict(id="xu_chen2023", authors="Y. Xu and Z. X. Chen", year=2023,
         title="Direct numerical simulations of the Taylor-Green Vortex interacting with a hydrogen diffusion flame: Reynolds number and non-unity Lewis number effects",
         url="https://arxiv.org/html/2302.07006v1",
         used_for="Section II.2: fuel/air slab, tanh mixing function and HP equilibrium construction."),
]


def cold_reference(gas, mach, reynolds=1600., temperature=350., pressure=101325.):
    gas.TPY = temperature, pressure, {"O2": .233, "N2": .767}
    rho, sound, mu, cp, cv = gas.density, gas.sound_speed, gas.viscosity, gas.cp_mass, gas.cv_mass
    speed = mach * sound
    length = reynolds * mu / (rho * speed)
    return dict(reference_temperature_K=temperature, reference_pressure_Pa=pressure,
        reference_density_kg_m3=rho, reference_sound_speed_m_s=sound, velocity_scale_m_s=speed,
        length_scale_m=length, box_side_m=2*math.pi*length, flow_time_s=length/speed,
        mach_reference=mach, reynolds_reference=rho*speed*length/mu,
        gamma_reference=cp/cv, viscosity_reference_Pa_s=mu,
        prandtl_reference=mu*cp/gas.thermal_conductivity)


def make_reacting_profile(gas, ref, path):
    side, cold, pressure = ref["box_side_m"], ref["reference_temperature_K"], ref["reference_pressure_Pa"]
    radius, stiffness = side/8, 3.
    half, maximum_enthalpy_error = [], 0.
    for x in np.linspace(0, side/2, 513):
        psi = .5*(1+math.tanh(stiffness*(abs(x-side/2)-radius)/radius))
        initial = {"H2": .0556*(1-psi), "O2": .233*psi}
        initial["N2"] = 1-sum(initial.values())
        gas.TPY = cold, pressure, initial
        enthalpy = gas.enthalpy_mass
        gas.equilibrate("HP", rtol=1e-10, max_steps=2000)
        if min(gas.Y) < -1e-12:
            raise ValueError("HP equilibrium returned inadmissible composition")
        y = np.maximum(gas.Y, 0); y /= y.sum()
        gas.TPY = gas.T, pressure, y
        maximum_enthalpy_error = max(maximum_enthalpy_error, abs(gas.enthalpy_mass-enthalpy))
        if not 300 < gas.T < 3500:
            raise ValueError("Profile outside the common mechanism temperature range")
        half.append([float(x), gas.density, 0., gas.T, pressure, *map(float, y)])
    # Solve one half only, then mirror: endpoint and slab symmetry are exact.
    table = half + [[side-row[0], *row[1:]] for row in reversed(half[:-1])]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "rho", "u", "T", "p", *gas.species_names])
        writer.writerows(table)
    return dict(rows=len(table), min_temperature_K=min(r[3] for r in table),
        max_temperature_K=max(r[3] for r in table), maximum_HP_enthalpy_error_J_kg=maximum_enthalpy_error,
        profile_sha256=sha(path), construction="Full HP equilibrium temperature and composition; periodic mirrored table.")


def main():
    case_dir, data_dir = ROOT / "cases/tgv", HERE / "data"
    case_dir.mkdir(parents=True, exist_ok=True); data_dir.mkdir(parents=True, exist_ok=True)
    mechanism = ROOT / "cases/LiDryer.yaml"
    provenance = json.loads((ROOT / "baseline_provenance.json").read_text(encoding="utf-8-sig"))
    if sha(mechanism) != provenance["mechanism_sha256"]:
        raise ValueError("Pinned Li-Dryer mechanism changed")
    source = ct.Solution(str(mechanism))
    air = ct.Solution(thermo="ideal-gas", kinetics="gas",
        species=[source.species("O2"), source.species("N2")], reactions=[], transport_model="mixture-averaged")
    air.write_yaml(str(case_dir / "air.yaml"), header=False)
    refs = {"low_mach": cold_reference(air, .1), "compressible": cold_reference(air, .5),
            "reacting": cold_reference(source, .5)}
    profile = make_reacting_profile(source, refs["reacting"], data_dir / "reacting_profile.csv")
    jobs = []
    for name, flux in (("low_mach", "lf"), ("low_mach", "hllc"), ("compressible", "hllc"), ("reacting", "hllc")):
        ref, reacting = refs[name], name == "reacting"
        for n in (32, 64):
            stem = f"{name}_{flux}_{n}"
            case = {
                "Mesh": {"cells": f"{n},{n},{n}", "lower": "0,0,0",
                    "upper": ",".join([format(ref["box_side_m"], ".17g")]*3),
                    "periodic": "true,true,true", "degree": "1"},
                "Physics": {"mechanism": "cases/LiDryer.yaml" if reacting else "cases/tgv/air.yaml",
                    "reacting": str(reacting).lower(), "diffusion": "true", "br2 eta": "4"},
                "Numerics": {"initial projection": "nodal", "mass": "exact", "fluid quadrature": "gll",
                    "chemistry quadrature": "gauss_p_plus_1", "correction": "aswin", "flux": flux,
                    "viscous method": "br2", "chemistry estimator": "cantera_bound"},
                "Initial": {"type": "taylor_green", "temperature": "350", "pressure": "101325",
                    "composition": "O2:0.233,N2:0.767", "composition basis": "mass"},
                "Taylor Green": {"length scale": format(ref["length_scale_m"], ".17g"),
                    "velocity scale": format(ref["velocity_scale_m_s"], ".17g"),
                    "reference density": format(ref["reference_density_kg_m3"], ".17g"),
                    "thermodynamics": "profile" if reacting else "uniform_temperature"},
                "Time": {"integrator": "ssprk3", "final time": format(.1*ref["flow_time_s"], ".17g"),
                    "dt": "0", "dt max": format(.001*ref["flow_time_s"], ".17g"), "cfl": "0.15",
                    "diffusion cfl": "0.5", "chemistry cfl": "0.5", "max steps": "1000000"},
                "Output": {"directory": f"results/tgv/{stem}", "every steps": "100",
                    "history every steps": "10", "snapshots": "false", "csv snapshots": "false"},
            }
            if reacting:
                case["Initial"]["profile"] = "verification/tgv/data/reacting_profile.csv"
            filename = case_dir / f"{stem}.prm"
            write_case(filename, case)
            components, basis = (13 if reacting else 6), 8
            jobs.append(dict(name=stem, family=name, flux=flux, cells_per_axis=n, degree=1,
                components=components, scalar_dofs=(n*2)**3, conservative_dofs=n**3*basis*components,
                scalar_storage_lower_bound_bytes=8*n**3*basis*components*8,
                parameter_file=str(filename.relative_to(ROOT)), parameter_sha256=sha(filename),
                end_time_star=.1, **ref))
    save(HERE / "references.json", REFERENCES)
    save(HERE / "manifest.json", dict(status="setup_only", cantera=ct.__version__,
        source_mechanism_sha256=sha(mechanism), inert_air_sha256=sha(case_dir / "air.yaml"),
        reacting_profile=profile, cases=jobs,
        adaptations=["Cantera variable thermodynamics/transport retained; constant-gamma/Pr reference curves are not an exact model match.",
            "350 K cold state instead of 300 K to leave thermodynamic-range margin.",
            "Re=1600 length set from the actual cold-air Cantera viscosity; finite-Mach choices are M=0.5.",
            "Reacting profile uses Li-Dryer rather than the paper's Boivin mechanism; full HP-equilibrium T and Y are initialized.",
            "M=0.5 reacting variant is an adaptation, not a numbered Xu-Chen DNS case.",
            "32/64 cubed Q1 cells and t*=0.1 are laptop startup cases; no DNS-resolution claim."]))
    print(f"Prepared {len(jobs)} SSPRK3 cases and periodic reacting profile ({profile['rows']} rows).")


if __name__ == "__main__":
    main()
