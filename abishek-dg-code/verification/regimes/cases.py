"""Prepare physical inputs and independent references for the six-case campaign."""
from pathlib import Path
import shutil
import sys

import cantera as ct
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference_suite"))
from common import ROOT, SPECIES, MECHANISM_SHA, check_data, csv, read, save, sha

DATA = HERE.parent / "reference_suite/data"
PINNED = HERE.parent / "results/aswin_pelec_baseline_20261031_152952_788702/references"
MESHES = dict(ignition=(4, 8), flame=(256, 512), advection=(16, 32),
              diffusion=(32, 64), sweep=(4, 8), hotspot=(32, 64))
# Choose a short periodic wavelength so diffusive stability can govern the fine grids.
LENGTH = dict(ignition=.001, sweep=.001, flame=.03, advection=.002,
              diffusion=.0001, tracer=.0001, hotspot=.001)
P = 101325.
X = "H2:2,O2:1,N2:3.76"


def variants(family, mode):
    if family == "diffusion":
        return ["diffusion", "tracer"]
    if family == "sweep":
        return [f"sweep_{t}K_{a}atm" for t in (1150, 1300) for a in (1, 3)]
    return [family]


def tracer_gas(source, path):
    # Equal masses, enthalpies and collision parameters give constant binary D.
    species = []
    for name in ("N2A", "N2B"):
        data = source.species("N2").input_data
        data["name"] = name
        species.append(ct.Species.from_dict(data))
    gas = ct.Solution(thermo="ideal-gas", kinetics="gas", species=species,
                      reactions=[], transport_model="mixture-averaged")
    gas.write_yaml(str(path), header=False)
    return ct.Solution(str(path))


def reactor(gas):
    r = ct.IdealGasReactor(gas, energy="on", volume=1., clone=True)
    net = ct.ReactorNet([r])
    net.rtol, net.atol = 1e-11, 1e-20
    return r, net


def end_time(kind, mode, gas):
    if mode == "smoke":
        return 5e-12
    if mode == "pilot":
        return 2e-8 if kind in ("ignition", "sweep") else 2e-9
    if kind == "sweep":
        r, net = reactor(gas)
        while r.T < gas.T + 400 and net.time < 5e-3:
            net.step()
        if r.T < gas.T + 400:
            raise RuntimeError("No 400 K ignition rise inside the 5 ms reference window")
        return 1.8 * net.time
    return dict(ignition=2e-4, flame=1e-5, advection=LENGTH["advection"]/180.,
                diffusion=1e-7, tracer=4e-7, hotspot=8e-6)[kind]


def prepare(folder, family, variant, mode):
    folder.mkdir(parents=True, exist_ok=True)
    kind = "tracer" if variant == "tracer" else family
    src = DATA / "LiDryer.yaml"
    if sha(src) != MECHANISM_SHA:
        raise ValueError("LiDryer mechanism differs from the frozen reference")
    mech = folder / "mechanism.yaml"
    gas = ct.Solution(str(src))
    if kind == "tracer":
        gas = tracer_gas(gas, mech)
    else:
        shutil.copyfile(src, mech)
    assert kind == "tracer" or gas.species_names == SPECIES
    length = LENGTH[kind]
    meta = dict(family=family, variant=variant, length=length, cantera=ct.__version__)
    if kind in ("ignition", "flame"):
        check_data(DATA, kind)
        shutil.copyfile(DATA / f"{kind}_initial.csv", folder / "initial.csv")
        if kind == "ignition":
            shutil.copyfile(DATA / "ignition_reference.csv", folder / "reactor.csv")
        else:
            for name in ("LiDryer.yaml", "flame_initial.csv"):
                if sha(DATA/name) != sha(PINNED/name):
                    raise ValueError("Frozen flame data differ from the PeleC initial condition")
            shutil.copyfile(PINNED / "pelec_profiles.npz", folder / "flame.npz")
    else:
        rows, pmf = [], []
        grid = np.linspace(0, length, 4097) if kind in ("hotspot", "diffusion") else (0, length)
        for x in grid:
            angle = 2*np.pi*x/length
            velocity = 0.
            if kind == "advection":
                gas.TPX = 800, P, X
                velocity = 180.
            elif kind == "tracer":
                gas.TPY = 800, P, [.5, .5]
                meta["D"] = float(gas.binary_diff_coeffs[0, 1])
            elif kind == "sweep":
                _, kelvin, atm = variant.split("_")
                gas.TPX = int(kelvin[:-1]), int(atm[:-3])*P, X
            elif kind == "diffusion":
                gas.TPX = 850+60*np.sin(2*angle), P, {"H2": .34+.04*np.cos(2*angle), "N2": .66-.04*np.cos(2*angle)}
            elif kind == "hotspot":
                gas.TPX = 1050+550*np.exp(5*(-np.cos(angle)-1)), P, X
            rows.append([x, gas.density, velocity, gas.T, gas.P, *gas.Y])
            if kind in ("diffusion", "hotspot"):
                pmf.append([100*x, gas.T, 100*velocity, .001*gas.density, *gas.X])
        csv(folder/"initial.csv", ["x", "rho", "u", "T", "p", *gas.species_names], rows)
        if pmf:
            with (folder/"pmf.dat").open("w") as f:
                f.write("VARIABLES = "+" ".join(f'"{s}"' for s in ["X","temp","u","rho",*SPECIES])+"\n")
                f.write(f"ZONE I={len(pmf)} FORMAT=POINT\n")
                np.savetxt(f, pmf, fmt="%.17g")
    end = end_time(kind, mode, gas)
    if kind == "sweep":
        r, net = reactor(gas)
        rows = []
        for t in np.linspace(0, end, 2001):
            if t:
                net.advance(float(t))
            g = r.phase
            rows.append([t, g.T, g.P, g.density, g.int_energy_mass, *g.Y])
        csv(folder/"reactor.csv", ["time","T","p","rho","e",*["Y_"+s for s in SPECIES]], rows)
    meta.update(end=end, solver_case="ignition" if kind=="sweep" else kind,
                periodic=kind!="flame", reacting=kind in ("ignition","flame","sweep","hotspot"),
                diffusion=kind in ("flame","diffusion","tracer","hotspot"),
                files={f.name:sha(f) for f in folder.iterdir() if f.is_file() and f.name!="case.json"})
    save(folder/"case.json", meta)
    return meta


def verified(folder):
    meta = read(folder/"case.json")
    for name, digest in meta["files"].items():
        if sha(folder/name) != digest:
            raise ValueError(f"Prepared input changed: {folder/name}")
    return meta
