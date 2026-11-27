#!/usr/bin/env python3
"""Honest numerical comparisons: smoke completion is never validation."""
import argparse
from pathlib import Path
import numpy as np
from common import read, save, table, SPECIES

def scalar(x):
    return float(x) if np.isfinite(x) else None

def errors(actual, expected):
    valid=np.isfinite(actual)&np.isfinite(expected)
    if not valid.any(): return {"max_abs":None,"rms":None,"invalid":int(len(actual))}
    e=np.asarray(actual)[valid]-np.asarray(expected)[valid]
    return dict(max_abs=float(np.max(np.abs(e))),rms=float(np.sqrt(np.mean(e*e))),invalid=int((~valid).sum()))

def compare(a,b,coordinate="x",names=("rho","u","T","p","Y_H2","Y_O2","Y_H2O","Y_OH")):
    result={}
    mask=(a[coordinate]>=b[coordinate][0])&(a[coordinate]<=b[coordinate][-1])
    for name in names:
        column=name if name in b.dtype.names else name.removeprefix("Y_")
        result[name]=errors(a[name][mask],np.interp(a[coordinate][mask],b[coordinate],b[column]))
    return result

def plot_profiles(directory,ours,reference,label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax,name,unit in zip(axes.flat,["T","p","u","Y_OH"],["K","Pa","m/s","mass fraction"]):
        column=name if name in reference.dtype.names else name.removeprefix("Y_")
        ax.plot(reference["x"]*1000,reference[column],"k-",lw=1.5,label=label)
        ax.plot(ours["x"]*1000,ours[name],"-",lw=.8,label="our DG")
        ax.set(xlabel="x [mm]",ylabel=f"{name} [{unit}]"); ax.grid(alpha=.25)
    axes.flat[0].legend(); fig.savefig(directory/"comparison.png",dpi=160); plt.close(fig)

def analyze(output):
    output=Path(output); manifest=read(output/"manifest.json"); report={}; lines=[]
    smoke=manifest["smoke_only"]
    lines.append("# Independent reference suite\n")
    lines.append("Five-step SMOKE: execution checks only; no accuracy claim.\n" if smoke else
        "These are verification comparisons, not experimental validation. Inspect refinement and model differences before accepting accuracy.\n")
    for case,config in manifest["cases"].items():
        directory=output/case; result={"execution":config["status"]}; report[case]=result
        lines.append(f"## {case}\n")
        if config["status"]!="completed":
            result["error"]=config.get("error","incomplete"); lines.append(f"FAILED: {result['error']}\n"); continue
        status=read(directory/"status.json"); result.update(status)
        initial=table(directory/"initial.csv"); final=table(directory/"final.csv"); history=table(directory/"history.csv")
        result["invalid_final_samples"]=int(np.sum(final["invalid"]))
        result["raw_min_Y"]=scalar(np.min(final["raw_Y_min"]))
        result["pressure_range_Pa"]=[scalar(np.nanmin(final["p"])),scalar(np.nanmax(final["p"]))]
        # Report the chosen projection separately from nodal species correction.
        result["projection"]=status.get("projection",manifest.get("numerics",{}).get("projection","l2"))
        source=table(output/"references"/f"{case}_initial.csv")
        projected_path=directory/"initial_uncorrected.csv"
        projected=table(projected_path) if projected_path.is_file() else initial
        def projection_errors(samples,names):
            if case=="detonation":
                front=read(output/"references/detonation.json")["initial_shock_m"]
                # Exclude the two distinct traces at the shock from a single-valued reference.
                samples=samples[np.abs(samples["x"]-front)>1e-12*source["x"][-1]]
            return {k:errors(samples[k],np.interp(samples["x"],source["x"],source[k])) for k in names}
        result["initial_projection_errors"]=projection_errors(projected,["T","p","rho","u"])
        result["initial_after_correction_errors"]=projection_errors(initial,["T","p","rho","u"])
        result["initial_correction_changes"]={k:errors(initial[k],projected[k]) for k in ["T","p","rho","u","rhoE"]}
        nodes_path=directory/"projection_nodes.csv"
        if nodes_path.is_file():
            result["projection_node_errors"]=projection_errors(table(nodes_path),["T","p","u"])
        lines.append(f"Projection: {result['projection']}; projection errors are measured before species correction.\n")
        lines.append(f"Steps: {status['steps']}; simulated time: {status['time_s']:.8g} s; wall: {status['wall_s']:.3f} s.\n")
        lines.append(f"Final sampled p range: {result['pressure_range_Pa']} Pa; invalid raw samples: {result['invalid_final_samples']}; raw minimum Y: {result['raw_min_Y']}.\n")
        if case=="ignition":
            ref=table(output/"references/ignition_reference.csv")
            t=history["time"]
            if t[-1]>ref["time"][-1]*(1+1e-12):
                result["reference_status"]="OUTSIDE_REFERENCE_TIME"; lines.append("Reference time does not cover this run.\n"); continue
            result["errors"]={"T":errors(.5*(history["T_min"]+history["T_max"]),np.interp(t,ref["time"],ref["T"])),
                "p":errors(.5*(history["p_min"]+history["p_max"]),np.interp(t,ref["time"],ref["p"]))}
            for s in SPECIES:
                result["errors"]["Y_"+s]=errors(history["mean_Y_"+s],np.interp(t,ref["time"],ref["Y_"+s]))
            result["relative_mass_drift"]=float(np.max(np.abs(history["mass_change"]))/history["mass"][0])
            result["relative_energy_drift"]=float(np.max(np.abs(history["energy_change"]))/max(abs(history["energy"][0]),1e-30))
            result["max_spatial_T_spread_K"]=float(np.max(history["T_max"]-history["T_min"]))
            if len(t)>2 and history["T_max"][-1]>history["T_max"][0]+400:
                result["ignition_delay_peak_dTdt_s"]=float(t[np.argmax(np.gradient(.5*(history["T_min"]+history["T_max"]),t))])
            result["reference_ignition_delay_s"]=read(output/"references/ignition.json")["ignition_delay_peak_dTdt_s"]
            result["reference_status"]="SMOKE_ONLY" if smoke else "COMPARED; repeat at dt/2"
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
            selected=ref["time"]<=max(t[-1],1e-20)
            for axis,name,key in [(ax[0],"T","T_max"),(ax[1],"p","p_max")]:
                axis.plot(ref["time"][selected]*1e6,ref[name][selected],"k-",label="Cantera constant-volume")
                axis.plot(t*1e6,history[key],"--",label="our DG"); axis.set(xlabel="time [microseconds]",ylabel=name); axis.legend()
            fig.savefig(directory/"comparison.png",dpi=160); plt.close(fig)
        elif case=="flame":
            fine=directory/"pelec_fine/final.csv"; coarse=directory/"pelec_coarse/final.csv"
            if not fine.is_file() or not coarse.is_file():
                result["reference_status"]="PENDING_PELEC; DG execution alone cannot validate the flame"
            else:
                ref=table(fine); ref0=table(coarse)
                result["errors_vs_pelec_fine"]=compare(final,ref)
                result["reference_refinement_change"]=compare(ref0,ref)
                result["reference_status"]="COMPARED; inspect PeleC refinement changes, then refine DG separately"
                result["transport_difference"]=read(output/"references/flame.json")["known_difference"]
                result["boundary_note"]="Both codes prescribe exterior inlet/products states, with diffusive Dirichlet data. This is not an NSCBC test."
                plot_profiles(directory,final,ref,"PeleC fine, same time")
        else:
            ref=table(output/"references/detonation_reference.csv")
            meta=read(output/"references/detonation.json"); front=meta["initial_shock_m"]
            # Avoid claiming a shock's pointwise maximum converges uniformly.
            h=meta["length_m"]/config["cells"]
            regular=final[np.abs(final["x"]-front)>2*h]
            # Reference has a double entry at the discontinuity; split into
            # left and right branches before any interpolation.
            left=ref[ref["x"]<=front][:-1]; right=ref[ref["x"]>=front][1:]
            result["errors_behind_shock"]=compare(regular[regular["x"]<front],left)
            result["errors_ahead_shock"]=compare(regular[regular["x"]>front],right)
            pressure=.5*(ref["p"][-1]+left["p"][-1])
            finite=final[np.isfinite(final["p"])]; crosses=[]
            for j in range(1,len(finite)):
                if finite["p"][j-1]>=pressure>finite["p"][j]:
                    x0,x1=finite["x"][j-1:j+1]; p0,p1=finite["p"][j-1:j+1]
                    crosses.append(float(x0+(pressure-p0)*(x1-x0)/(p1-p0)))
            measured=min(crosses,key=lambda x:abs(x-front)) if crosses else None
            result["shock_displacement_m"]=None if measured is None else measured-front
            result["induction_length_m"]=meta["induction_length_m"]
            result["cells_per_induction_length"]=meta["induction_length_m"]/h
            result["reference_status"]="SMOKE_ONLY" if smoke else "COMPARED; refine mesh and dt; monitor shock drift and any physical instability"
            plot_profiles(directory,final,ref,"SDToolbox stationary ZND")
        lines.append(result["reference_status"]+".\n")
        for key in ["errors","errors_vs_pelec_fine","reference_refinement_change","errors_behind_shock"]:
            if key in result:
                lines.append(f"{key}:\n\n| Field | Max absolute | RMS |\n|---|---:|---:|\n")
                for name,e in result[key].items(): lines.append(f"| {name} | {e['max_abs']} | {e['rms']} |\n")
                lines.append("\n")
        if case!="ignition": lines.append("Mass/energy changes in history are open-domain inventory changes, not conservation errors (boundary fluxes are not subtracted).\n")
    save(output/"summary.json",report); (output/"REPORT.md").write_text("\n".join(lines))
    print("REPORT",output/"REPORT.md",flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("output",type=Path)
    analyze(p.parse_args().output)
