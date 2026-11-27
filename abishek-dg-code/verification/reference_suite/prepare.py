#!/usr/bin/env python3
"""Prepare independent references and identical initial data; no DG runs."""
import argparse
import shutil
import sys
from pathlib import Path
import numpy as np
import cantera as ct
from common import HERE, ROOT, PELEC_SHA, PHYSICS_SHA, MECHANISM_SHA, SPECIES, sha, save, csv

def row(gas, x, u):
    return [x, gas.density, u, gas.T, gas.P, *gas.Y]

def profile(path, rows):
    csv(path, ["x", "rho", "u", "T", "p", *SPECIES], rows)

def finish(data, case, meta, files):
    meta.update(case=case, cantera_version=ct.__version__, species=SPECIES,
                mechanism_source=f"https://github.com/Pele-Suite/PelePhysics/blob/{PHYSICS_SHA}/Mechanisms/LiDryer/mechanism.yaml",
                files={f: sha(data / f) for f in ["LiDryer.yaml", *files]})
    save(data / f"{case}.json", meta)
    print("PREPARED", case, flush=True)

def ignition(data, mechanism):
    gas = ct.Solution(str(mechanism)); gas.TPX = 1100, 101325, "H2:2,O2:1,N2:3.76"
    profile(data / "ignition_initial.csv", [row(gas, 0, 0), row(gas, .001, 0)])
    reactor = ct.IdealGasReactor(gas, energy="on", volume=1., clone=True)
    network = ct.ReactorNet([reactor]); network.rtol = 1e-11; network.atol = 1e-20
    rho0, e0 = gas.density, gas.int_energy_mass
    rows = []
    for t in np.linspace(0, 2e-4, 2001):
        if t: network.advance(float(t))
        g = reactor.phase
        rows.append([t, g.T, g.P, g.density, g.int_energy_mass, *g.Y])
    csv(data / "ignition_reference.csv", ["time", "T", "p", "rho", "e", *["Y_"+s for s in SPECIES]], rows)
    arr = np.asarray(rows)
    tau = float(arr[np.argmax(np.gradient(arr[:, 1], arr[:, 0])), 0])
    finish(data, "ignition", dict(final_time_s=2e-4, length_m=.001,
        temperature_K=1100, pressure_Pa=101325, X="H2:2,O2:1,N2:3.76",
        reference="Cantera IdealGasReactor: adiabatic, constant volume, no spatial gradients",
        ignition_delay_peak_dTdt_s=tau, rho0=rho0, e0=e0,
        reference_relative_density_drift=float(np.max(abs(arr[:, 3]/rho0-1))),
        reference_relative_energy_drift=float(np.max(abs(arr[:, 4]-e0))/max(abs(e0),1)),
        boundary="periodic", diffusion=False), ["ignition_initial.csv", "ignition_reference.csv"])

def flame(data, mechanism, smoke):
    gas = ct.Solution(str(mechanism)); gas.TPX = 350, 101325, "H2:.8,O2:1,N2:3.76"
    length = .03
    if smoke:
        fresh = gas.Y.copy(); gas.equilibrate("HP"); hotT, hotY = gas.T, gas.Y.copy()
        xs = np.linspace(0, length, 301); rows = []
        for x in xs:
            a = .5*(1+np.tanh((x-.015)/.002))
            gas.TPY = 350+a*(hotT-350), 101325, (1-a)*fresh+a*hotY
            rows.append(row(gas, x, .3*1.0/gas.density))
        initializer = "SMOKE ONLY: synthetic smooth profile, not a flame reference"
        speed = None
    else:
        f = ct.FreeFlame(gas, width=.02)
        f.transport_model = "mixture-averaged"; f.soret_enabled = False
        f.set_refine_criteria(ratio=3, slope=.05, curve=.08)
        f.solve(loglevel=1, auto=True)
        # This is INITIAL DATA ONLY. The compressible target is evolved PeleC.
        mid = np.interp(.5*(f.T[0]+f.T[-1]), f.T, f.grid)
        grid = f.grid-mid+.015
        xs = np.unique(np.r_[0., grid[(grid>0)&(grid<length)], length])
        rows = []
        for x in xs:
            Y = np.array([np.interp(x, grid, f.Y[k]) for k in range(gas.n_species)])
            Y = np.maximum(Y, 0); Y /= Y.sum()
            gas.TPY = np.interp(x, grid, f.T), 101325, Y
            rows.append(row(gas, x, np.interp(x, grid, f.velocity)))
        speed = float(f.velocity[0])
        initializer = "Cantera mixture-averaged FreeFlame at 350 K, phi=.4; initialization only"
    profile(data / "flame_initial.csv", rows)
    pmf = []
    for r in rows:
        gas.TPY = r[3], r[4], r[5:]
        pmf.append([r[0]*100, r[3], r[2]*100, r[1]*.001, *gas.X])
    with (data / "flame_pmf.dat").open("w") as out:
        out.write('VARIABLES = '+" ".join('"'+s+'"' for s in ["X","temp","u","rho",*SPECIES])+"\n")
        out.write(f"ZONE I={len(pmf)} FORMAT=POINT\n")
        np.savetxt(out, pmf, fmt="%.17g")
    finish(data, "flame", dict(final_time_s=1e-5, length_m=length,
        temperature_K=350, pressure_Pa=101325, phi=.4, smoke_only=smoke,
        initializer=initializer, initial_flame_speed_m_s=speed,
        reference="Time-evolved compressible planar PeleC PMF, not FreeFlame output",
        pelec_revision=PELEC_SHA, pelephysics_revision=PHYSICS_SHA,
        boundary="prescribed exterior states; fresh inlet and products outlet; no NSCBC validation",
        transport="mixture averaged, corrected species mass flux, enthalpy diffusion, Fourier heat, Stokes viscosity; no Soret or barodiffusion",
        known_difference="PelePhysics Simple polynomial fits vs direct Cantera transport. Quantify with refinement; do not call residual differences discretization error alone.",
        stock_profile_note="Upstream bundled file actually starts at 298 K although its filename says 300. Both codes here use the same newly generated 350 K data, within unmodified thermo ranges."),
        ["flame_initial.csv", "flame_pmf.dat"])

def sdtoolbox_path(explicit):
    if explicit:
        paths = [Path(explicit)]
    else:
        paths = list((ROOT.parent / "aswin-dg-WENO").glob("**/Python3/sdtoolbox/postshock.py"))
        paths = [p.parent.parent for p in paths]
    if not paths: raise RuntimeError("SDToolbox not found; pass --sdtoolbox /path/to/Python3")
    directory = paths[0].resolve()
    if directory.name == "sdtoolbox": directory = directory.parent
    sys.path.insert(0, str(directory))
    return directory

def detonation(data, mechanism, explicit):
    from pathlib import Path
    directory = sdtoolbox_path(explicit)
    from sdtoolbox.postshock import CJspeed, PostShock_fr
    from sdtoolbox.znd import zndsolve
    import sdtoolbox.config as sdconfig
    import sdtoolbox.znd as sdznd
    sdconfig.ERRFT=1e-10
    sdconfig.ERRFV=1e-10
    # SDToolbox's old one-sided 0.1% density finite difference introduces
    # ~3e-5 enthalpy-flux drift even with tight ODE tolerances. For this ideal
    # gas, Cantera provides the exact frozen sound speed sqrt(cp/cv*R*T).
    # This in-memory reference adapter changes no SDToolbox or solver file.
    sdznd.soundspeed_fr=lambda gas: gas.sound_speed
    X="H2:2,O2:1,N2:3.76"; T0=350.; p0=101325.
    cj=float(CJspeed(p0,T0,X,str(mechanism)))
    ratio=1.15; D=ratio*cj
    upstream=ct.Solution(str(mechanism)); upstream.TPX=T0,p0,X
    shock=PostShock_fr(D,p0,T0,X,str(mechanism))
    result=zndsolve(shock,upstream,D,t_end=1e-4,max_step=2e-7,
                    relTol=2e-10,absTol=1e-14,advanced_output=False,Method="LSODA")
    if result["time"][-1]<.999e-4: raise RuntimeError("ZND reference integration stopped early")
    distance=np.asarray(result["distance"]); therm=np.abs(result["thermicity"])
    peak=int(np.argmax(therm)); induction=float(distance[peak])
    tail=np.where((np.arange(len(distance))>peak)&(therm<1e-7*therm[peak]))[0]
    if not len(tail): raise RuntimeError("ZND tail has not relaxed; reference is incomplete")
    end=int(tail[0]); Ldown=max(1.2*distance[end],30*induction)
    length=float(4*Ldown/3); front=.75*length
    g=ct.Solution(str(mechanism)); rows=[]
    # Shock-fixed coordinates: fresh gas on the right moves left at -D;
    # products move left at -rho_fresh*D/rho. Both reservoirs are stationary.
    for i in range(end,-1,-1):
        g.DPY=float(result["rho"][i]),float(result["P"][i]),result["species"][:,i]
        rows.append(row(g,front-float(distance[i]),-D*upstream.density/g.density))
    rows.insert(0,[0.,*rows[0][1:]])
    rows.append(row(upstream,front,-D)); rows.append(row(upstream,length,-D))
    profile(data / "detonation_initial.csv",rows)
    profile(data / "detonation_reference.csv",rows)
    # Independent Rankine-Hugoniot and reacting-zone flux checks.
    mass=[]; momentum=[]; enthalpy=[]
    for r in rows:
        g.TPY=r[3],r[4],r[5:]
        mass.append(r[1]*r[2]); momentum.append(r[4]+r[1]*r[2]**2)
        enthalpy.append(g.enthalpy_mass+.5*r[2]**2)
    residuals={k:float(np.ptp(v)/max(abs(v[-1]),1)) for k,v in
               [("mass",mass),("momentum",momentum),("stagnation_enthalpy",enthalpy)]}
    if max(residuals.values())>1e-5: raise RuntimeError(f"ZND conservation check failed: {residuals}")
    finish(data,"detonation",dict(final_time_s=min(2e-6,5*induction/D),length_m=length,
        initial_shock_m=front,temperature_K=T0,pressure_Pa=p0,X=X,
        cj_speed_m_s=cj,D_m_s=D,D_over_Dcj=ratio,overdrive_f=ratio**2,
        induction_length_m=induction,reference_flux_relative_spread=residuals,
        sdtoolbox_files={str(p.relative_to(directory)):sha(p) for p in (directory/"sdtoolbox").glob("*.py")},
        reference_adapter="Exact Cantera ideal-gas frozen sound speed replaces SDToolbox one-sided finite difference; shock tolerances 1e-10. No upstream files modified.",
        reference="SDToolbox overdriven ZND, shock-fixed frame; inviscid reactive Euler",
        boundary="fixed fresh inflow on right, fixed downstream product reservoir on left",
        expected_shock_speed_in_simulation_frame_m_s=0.,diffusion=False,
        stability_note="Overdrive avoids the CJ sonic singularity; temporal stability is measured, not assumed."),
        ["detonation_initial.csv","detonation_reference.csv"])

if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",choices=["all","ignition","flame","detonation"],default="all")
    p.add_argument("--data",type=Path)
    p.add_argument("--smoke",action="store_true",help="Use synthetic smooth flame initialization only")
    p.add_argument("--sdtoolbox",type=Path)
    args=p.parse_args(); data=(args.data or HERE/("data_smoke" if args.smoke else "data")).resolve(); data.mkdir(parents=True,exist_ok=True)
    if sha(HERE/"sources/LiDryer.yaml")!=MECHANISM_SHA:
        raise ValueError("Bundled LiDryer YAML differs from the pinned source")
    mechanism=data/"LiDryer.yaml"; shutil.copyfile(HERE/"sources/LiDryer.yaml",mechanism)
    gas=ct.Solution(str(mechanism))
    if gas.species_names!=SPECIES: raise ValueError("Unexpected species order")
    for name in (["ignition","flame","detonation"] if args.case=="all" else [args.case]):
        if name=="ignition": ignition(data,mechanism)
        elif name=="flame": flame(data,mechanism,args.smoke)
        else: detonation(data,mechanism,args.sdtoolbox)
