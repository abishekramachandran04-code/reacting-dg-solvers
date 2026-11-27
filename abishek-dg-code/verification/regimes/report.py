"""Full-field and same-mesh temporal comparisons, including both face traces."""
import csv
from pathlib import Path
import sys

import numpy as np
import cantera as ct

from cases import HERE, verified
from common import read, save, sha, table
from pele_reference import levels
sys.path.insert(0,str(HERE.parent/"diagnostics"))
from full_field import Field, Thermodynamics, broken_curve

XI = np.linspace(0,1,129)


def errors(actual, ref):
    result = {}
    for k in ref:
        d = actual[k]-ref[k]
        # Each cell spans the same length. Half weights on its two traces.
        result[k] = dict(max_abs=float(np.max(abs(d))),
                         rms=float(np.sqrt(np.mean((d[:,:-1]**2+d[:,1:]**2)*.5))))
    return result


def interpolate(ref, x, periodic, length, keys):
    kw = {"period":length} if periodic else {}
    return {k:np.interp(x,ref["x"],ref[k],**kw) for k in keys}


def continuum(folder, meta, value, t, stage, mode, thermo, pelec_fields):
    keys = ["rho","u","p","T",*["Y_"+s for s in thermo.names]]
    x = value["x"]
    v = meta["variant"]
    if v=="advection" or v=="tracer":
        row = table(folder/"initial.csv")[0]
        ref = {k:np.full_like(x,row[k] if k in ("rho","u","p","T") else row[k[2:]]) for k in keys}
        k = 2*np.pi/meta["length"]
        if v=="advection":
            ref["rho"] *= 1+.1*np.sin(k*(x-row["u"]*t))
            ref["T"] = row["rho"]*row["T"]/ref["rho"]
        else:
            amp = .1*np.exp(-meta["D"]*k*k*t)
            ref["Y_N2A"] = .5+amp*np.sin(k*x)
            ref["Y_N2B"] = 1-ref["Y_N2A"]
        return "analytic",ref
    if (folder/"reactor.csv").exists():
        a = table(folder/"reactor.csv")
        return "Cantera CV",{k:(np.zeros_like(x) if k=="u" else np.full_like(x,np.interp(t,a["time"],a[k]))) for k in keys}
    if v=="flame":
        # The frozen PMF archive contains exactly two times.
        if t==0 or abs(t-1e-5)<1e-16:
            prefix = "initial_" if t==0 else "final_"
            with np.load(folder/"flame.npz") as f:
                ref = {k:f[prefix+k] for k in ["x",*keys]}
            return "PeleC N1024",interpolate(ref,x,False,meta["length"],keys)
        return "no time-matched frozen flame",{}
    fine = pelec_fields.get(levels(mode)[1])
    if fine is not None:
        reference = fine[stage]
        return "PeleC (fine)",interpolate(reference,x,True,meta["length"],keys)
    return "PeleC unavailable",{}


def ignition_history(h, folder):
    ref = table(folder/"reactor.csv")
    m = {}
    for k in ("T","p"):
        truth = np.interp(h["time"],ref["time"],ref[k])
        m["history_"+k+"_max_error"] = float(max(np.max(abs(h[k+edge]-truth)) for edge in ("_min","_max")))
    for k in (k for k in ref.dtype.names if k.startswith("Y_")):
        m["history_mean_"+k+"_max_error"] = float(np.max(abs(h["mean_"+k]-np.interp(h["time"],ref["time"],ref[k]))))
    def delay(t, temperature):
        if len(t)<3 or max(temperature)-temperature[0]<100:
            return None
        i = np.argmax(np.gradient(temperature,t))
        return float(t[i]) if 0<i<len(t)-1 else None
    m["DG_delay_s"] = delay(h["time"], .5*(h["T_max"]+h["T_min"]))
    m["reference_delay_s"] = delay(ref["time"],ref["T"])
    m["DG_peak_spatial_T_spread_K"] = float(np.max(h["T_max"]-h["T_min"]))
    m["maximum_history_sampling_interval_s"] = float(np.max(np.diff(h["time"])))
    return m


def load_pelec(folder, meta, mode, unavailable):
    fields = {}
    for n in levels(mode):
        f = folder/f"pelec_N{n}"
        try:
            provenance = read(f/"reference.json")
            if provenance["inputs"]["case"]!=sha(folder/"case.json"):
                raise ValueError(f"PeleC used different initial data in {f}")
            snapshots = []
            for stage in range(5):
                file = f"field_{stage}.csv"
                if sha(f/file)!=provenance["outputs"][file]:
                    raise ValueError(f"Changed PeleC profile {f/file}")
                data = table(f/file)
                if len(data)!=n or not all(np.isfinite(data[k]).all() for k in data.dtype.names):
                    raise ValueError(f"Invalid PeleC profile {f/file}")
                snapshots.append(data)
            fields[n] = snapshots
        except Exception as exc:
            unavailable[f"{meta['variant']}_N{n}"] = str(exc)
    return fields


def refinement(meta, mode, fields):
    lo,hi = levels(mode)
    if lo not in fields or hi not in fields:
        return None
    times = {}
    for stage in range(5):
        coarse,fine = fields[lo][stage],fields[hi][stage]
        keys = [k for k in fine.dtype.names if k!="x"]
        # Report difference at common physical coordinates, not an error bound.
        approx = interpolate(coarse,fine["x"],True,meta["length"],keys)
        times[stage] = {k:float(np.max(abs(fine[k]-approx[k]))) for k in keys}
    return times


def analyze(output, plot_key=None, *, raise_on_failure=True):
    output = Path(output)
    mode = read(output/"manifest.json")["mode"]
    runs = read(output/"runs.json")
    refs = {}
    for name,r in runs.items():
        if r["state"]=="complete" and r["role"]!="candidate":
            refs[r["variant"],r["cells"],r["degree"],r["role"]] = output/r["dir"]
    summaries, details, external, failures = [], {}, {}, {}
    pelec_fields, reference_unavailable = {}, {}
    # Process one discretization at a time, so the dense reference fields are
    # shared by its candidates and released before moving to the next mesh.
    groups = sorted({(r["variant"],r["cells"],r["degree"]) for r in runs.values()})
    for group in groups:
        v,n,p = group
        if plot_key and not any(name==plot_key and (r["variant"],r["cells"],r["degree"])==group for name,r in runs.items()):
            continue
        folder = output/"inputs"/v
        meta = verified(folder)
        thermo = Thermodynamics(folder/"mechanism.yaml")
        gas = ct.Solution(str(folder/"mechanism.yaml"))
        element_weights = np.array([[gas.n_atoms(k,e)*gas.atomic_weights[e]/gas.molecular_weights[k]
                                     for k in range(gas.n_species)] for e in range(gas.n_elements)])
        if v in ("diffusion","hotspot") and v not in external:
            pelec_fields[v] = load_pelec(folder,meta,mode,reference_unavailable)
            external[v] = refinement(meta,mode,pelec_fields[v])
        cache = {}
        def dg(directory, filename):
            return Field(directory/filename,p,thermo).at(XI)
        def temporal(role, filename):
            key = (*group,role)
            if key not in refs:
                return None
            if (role,filename) not in cache:
                cache[role,filename] = dg(refs[key],filename)
            return cache[role,filename]
        for name,r in runs.items():
            if group!=(r["variant"],r["cells"],r["degree"]) or (plot_key and name!=plot_key):
                continue
            if r["state"]!="complete":
                failures[name] = r.get("error",r["state"])
                continue
            d = output/r["dir"]
            try:
                s = read(d/"status.json")
                h = table(d/"history.csv")
                record = dict(run=name, case=v, cells=n, degree=p, scheme=r["scheme"],
                              scale=r["scale"], tolerance=r["tolerance"], role=r["role"],
                              wall_s=s["wall_s"], steps=s["steps"], retries=s["retries"],
                              mean_dt_s=s["time_s"]/s["steps"], invalid_samples_max=int(max(h["invalid_samples"])),
                              mass_change=h["mass_change"][-1], energy_change=h["energy_change"][-1])
                metrics = dict(timing=s)
                integrals = []
                for file in ("initial.csv","final.csv"):
                    f = Field(d/file,p,thermo)
                    integrals.append(np.einsum("c,ck->k",f.right-f.left,f.coeff[:,0,:]))
                change = integrals[1]-integrals[0]
                record["momentum_change"] = float(change[1])
                record["mass_relative_change"] = float(change[0]/integrals[0][0])
                species_change = np.r_[change[3:],change[0]-sum(change[3:])]
                metrics["element_mass_changes_kg_per_m2"] = dict(zip(gas.element_names,element_weights@species_change))
                metrics["boundary"] = "periodic" if meta["periodic"] else "open reservoirs"
                if (folder/"reactor.csv").exists():
                    metrics.update(ignition_history(h,folder))
                if v=="hotspot":
                    i = int(np.argmax(np.gradient(h["T_max"],h["time"])))
                    metrics["peak_sampled_Tmax_rate"] = dict(time_s=float(h["time"][i]), x_m=float(h["x_T_max"][i]),
                                                             interior=bool(0<i<len(h)-1))
                stages = [0,4]
                if mode!="smoke" and v in ("diffusion","hotspot"):
                    stages = list(range(5))
                for stage in stages:
                    file = {0:"initial.csv",4:"final.csv"}.get(stage,f"snapshot_{stage}.csv")
                    actual = dg(d,file)
                    t = s["time_s"]*stage/4
                    source,reference = continuum(folder,meta,actual,t,stage,mode,thermo,pelec_fields.get(v,{}))
                    e = errors(actual,reference)
                    snap = dict(t=t,source=source,external_errors=e,
                                Tmin=float(actual["T"].min()),Tmax=float(actual["T"].max()),
                                max_abs_velocity=float(np.max(abs(actual["u"]))),
                                raw_Y_min=float(min(actual["Y_"+k].min() for k in thermo.names)))
                    metrics[f"field_{stage}"] = snap
                    fine = temporal("reference_fine",file)
                    coarse = temporal("reference_coarse",file)
                    keys = ["rho","u","p","T"]+["Y_"+k for k in thermo.names]
                    if fine is not None and coarse is not None:
                        ref = {k:fine[k] for k in keys}
                        snap["temporal_error"] = errors(actual,ref)
                        snap["coarse_fine_reference_difference"] = errors(coarse,ref)
                    if stage==4:
                        record["external_reference"] = source
                        for k in keys:
                            if k in e:
                                record["external_max_"+k] = e[k]["max_abs"]
                            if "temporal_error" in snap:
                                record["temporal_max_"+k] = snap["temporal_error"][k]["max_abs"]
                                record["refinement_max_"+k] = snap["coarse_fine_reference_difference"][k]["max_abs"]
                        if plot_key==name:
                            plot(output,name,actual,reference,source)
                summaries.append(record)
                details[name] = metrics
            except Exception as exc:
                failures[name] = str(exc)
    if plot_key and plot_key not in details:
        raise ValueError(f"Unknown, incomplete or invalid plot run {plot_key}")
    if plot_key:
        return
    save(output/"metrics.json",details)
    save(output/"pelec_refinement.json",external)
    save(output/"reference_unavailable.json",reference_unavailable)
    save(output/"unavailable.json",failures)
    cols = list(dict.fromkeys(k for row in summaries for k in row))
    with (output/"summary.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        w.writerows(summaries)
    print(f"RESULTS {output} — {len(summaries)} analyzed, {len(failures)} failed/incomplete",flush=True)
    if reference_unavailable:
        print(f"{len(reference_unavailable)} PeleC references unavailable; see reference_unavailable.json",flush=True)
    if failures and raise_on_failure:
        raise RuntimeError(f"See {output/'unavailable.json'}")
    return failures


def plot(output,name,field,ref,label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest = output/"plots"
    dest.mkdir(exist_ok=True)
    if not ref:
        raise ValueError("Plot needs a time-matched external reference")
    for key in ("T","p","u", *(["Y_N2A"] if "Y_N2A" in field else ["Y_H2"])):
        fig,ax = plt.subplots(layout="constrained")
        ax.plot(*broken_curve(field["x"]*1e3,ref[key]),"k--",label=label)
        ax.plot(*broken_curve(field["x"]*1e3,field[key]),label="DG")
        ax.set(xlabel="x [mm]",ylabel=key,title=name)
        ax.legend()
        fig.savefig(dest/f"{name}_{key}.png",dpi=140)
        plt.close(fig)


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--plot-run")
    args = p.parse_args()
    analyze(args.output,args.plot_run)
