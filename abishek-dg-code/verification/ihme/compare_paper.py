#!/usr/bin/env python3
"""Compare saved DG output exclusively with Lv-Ihme's published DG results."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def load(path):
    return np.atleast_1d(np.genfromtxt(path,delimiter=",",names=True))


def fit(history,h):
    good=np.isfinite(history["front"]) & (history["time"]>=.5*history["time"].max())
    t,x=history["time"][good],history["front"][good]
    if len(t)<6 or np.ptp(t)==0:return None,"insufficient late-time samples"
    v=float(np.polyfit(t-t[0],x,1)[0])
    return v,"under two cells travelled in fit window" if abs(v)*np.ptp(t)<2*h else "late-half trajectory fit"


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    args=p.parse_args();root=args.results.resolve()
    manifest=json.loads((root/"manifest.json").read_text())
    paper=root/"paper_reference"
    if not paper.is_dir():paper=HERE/"paper"
    provenance=json.loads((paper/"metadata.json").read_text())
    report=["# Direct comparison with Lv-Ihme's published DG results","",
            "Reference: JCP 270 (2014), Figs. 24-25 and Table 5. No newly computed Cantera flame is a reference.","",
            "Plot-extracted quantities are approximate, not author raw arrays. Temperature curves and filled flame-speed symbols are DG; Cantera symbols are excluded.","",
            "Exact thermo/transport-file identity to the paper remains unverified. Numerical choices are recorded per run. The optional Ihme spatial route is adapted to the existing unsplit RK/ARK framework, rather than reproducing the paper's Strang/SSPRK/BDF time algorithm.",""]
    summary={"comparison_target":"ihme_published_dg","paper_reference":provenance,"cases":{}}
    for case,run in manifest["runs"].items():
        folder=root/case;report += [f"## {case}",""]
        if not (folder/"status.json").exists():
            summary["cases"][case]={"status":"failed_or_interrupted","returncode":run["returncode"]}
            report += ["Failed/interrupted: no completed final profile. See the solver log.",""]
            continue
        status=json.loads((folder/"status.json").read_text())
        h=load(folder/"history.csv"); final=load(folder/"final.csv"); initial=load(folder/"initial.csv")
        c=run["case"]; velocity,note=fit(h,c["length_m"]/run["settings"]["cells"])
        metrics={"run_status":status,"front_velocity_m_per_s":velocity,"fit_note":note,
                 "initial_invalid_samples":int(initial["invalid"].sum()),
                 "final_invalid_samples":int(final["invalid"].sum()),
                 "final_raw_Y_min":float(np.min(final["raw_Y_min"]))}
        metrics["numerics"]={key:manifest["args"].get(key,default) for key,default in
            (("flux","hllc"),("reconstruction","conservative"),("limiter_method","compact_subcell"),("correction","aswin"),("integrator","imex"))}
        metrics["inventory_diagnostics"]={key:float(h[key][-1]) for key in
            ("mass_balance_error","energy_balance_error","ihme_energy_change","energy_balance_after_ihme",
             "ihme_double_flux_faces","ihme_conservative_faces","ihme_invalid_fallback_faces","ihme_weno_cells","ihme_weno_backtracks")
            if key in h.dtype.names}
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        axes[0,0].plot(h["time"]*1e6,h["front"]*1000)
        axes[0,0].set(xlabel="time [microseconds]",ylabel="T=400 K front x [mm]" if case=="premixed" else "shock x [mm]")
        axes[1,1].plot(final["x"]*1000,final["p"])
        axes[1,1].set(xlabel="x [mm]",ylabel="pressure [Pa]")
        if case=="premixed":
            phi=c["phi"]
            if abs(phi-1)>1e-10 or abs(c["argon_mole_fraction"]-.5)>1e-10:
                raise ValueError("Bundled profile references are only phi=1, 50% Ar")
            target=next(z["speed_m_per_s"] for z in provenance["flame_speed_fig25c"] if z["phi"]==phi)
            metrics["paper_DG_speed_approx_m_per_s"]=target
            metrics["paper_speed_extraction_uncertainty_m_per_s"]=provenance["speed_digitization_uncertainty_m_per_s"]
            if velocity is not None:
                lab=-velocity
                late=h["time"]>=.5*h["time"].max()
                fresh=float(np.mean(h["u_left"][late]))
                metrics.update(lab_propagation_speed_m_per_s=lab,
                               lab_speed_difference_from_paper_percent=100*(lab/target-1),
                               mean_inlet_velocity_m_per_s=fresh,
                               fresh_relative_speed_m_per_s=fresh-velocity,
                               fresh_relative_speed_difference_from_paper_percent=100*((fresh-velocity)/target-1))
            initialization=manifest["args"].get("initialization","unknown")
            metrics["initialization"]=initialization
            metrics["initialization_matches_published_description"]=initialization=="paper_step"
            report += [f"Published DG flame speed at phi=1, 50% Ar: approximately {target:.2f} +/- 0.01 m/s (Fig. 25(c), filled circle).",
                       "Track T=400 K as in the paper. Report laboratory propagation speed and inlet-relative speed separately: an evolving inlet velocity is a setup concern, not a reason to silently redefine the paper's reference.",""]
            if initialization!="paper_step":
                report += ["**Legacy run:** initialized from a computed Cantera travelling flame, rather than the paper's fresh/products initial condition. Re-analysis changes the reference target only; this does not make the old run a faithful benchmark reproduction.",""]
            reference=load(paper/"fig25a_temperature_phi1.csv")
            xp,Tp=reference["x_m"],reference["T_K"]
            # Find first rising 400 K crossing in the actual PDF curve.
            j=np.where((Tp[:-1]<400)&(Tp[1:]>=400))[0][0]
            paper_front=float(xp[j]+(400-Tp[j])/(Tp[j+1]-Tp[j])*(xp[j+1]-xp[j]))
            our_front=float(h["front"][-1])
            axes[0,1].plot((xp-paper_front)*1000,Tp,"--",label="Ihme DG, Fig. 25(a)")
            axes[0,1].plot((final["x"]-our_front)*1000,final["T"],label="our DG")
            axes[0,1].set(xlabel="x - x(T=400 K) [mm]",ylabel="temperature [K]",xlim=(-.5,3));axes[0,1].legend()
            metrics["paper_temperature_plateau_approx_K"]=float(Tp[-1])
            metrics["our_maximum_temperature_K"]=float(np.nanmax(final["T"]))
            if np.isfinite(our_front):
                aligned=final["x"]-our_front+paper_front
                expected=np.interp(aligned,xp,Tp)
                mask=(aligned>=xp.min())&(aligned<=xp.max())&(expected>305)&(expected<np.max(Tp)-5)&np.isfinite(final["T"])
                if mask.any():metrics["aligned_temperature_RMS_vs_extracted_paper_K"]=float(np.sqrt(np.mean((final["T"][mask]-expected[mask])**2)))
            oh=load(paper/"fig24a_OH_reference.csv")
            paper_peak=float(oh["Y_OH"].max());our_peak=float(final["Y_OH"].max())
            metrics.update(paper_fig24_OH_peak_approx=paper_peak,our_OH_peak=our_peak,
                           OH_peak_difference_percent=100*(our_peak/paper_peak-1))
            axes[1,0].plot((oh["x_m"]-oh["x_m"][np.argmax(oh["Y_OH"])])*1000,oh["Y_OH"],"--",label="Ihme DG, Fig. 24(a)")
            ours_x=final["x"][np.argmax(final["Y_OH"])]
            axes[1,0].plot((final["x"]-ours_x)*1000,final["Y_OH"],label="our DG")
            axes[1,0].set(xlabel="x - x(OH maximum) [mm]",ylabel="OH mass fraction",xlim=(-.3,1.2));axes[1,0].legend()
            report += ["OH comparison uses Fig. 24(a)'s black reference, explicitly labelled OH. Its plot origin is aligned at the OH maximum for shape visualization only; this is separate from the temperature T=400 K alignment.","",
                       "Fig. 25(b) is retained as printed but excluded from automatic species-error calculations: "+provenance["fig25b_warning"],""]
        else:
            targets=c["paper_targets"]
            metrics["paper_targets"]=targets
            if velocity is not None:metrics["speed_relative_error"]=abs(velocity/targets["speed_m_per_s"]-1)
            late=h[(h["time"]>=.5*h["time"].max())&(h["p_peak"]>0)]
            if len(late):
                metrics["mean_von_Neumann_pressure_Pa"]=float(np.mean(late["p_peak"]))
                metrics["mean_temperature_at_pressure_peak_K"]=float(np.mean(late["T_at_p_peak"]))
            axes[0,1].plot(final["x"]*1000,final["T"]);axes[0,1].set(xlabel="x [mm]",ylabel="temperature [K]")
            for sp in ("H2","OH","HO2"):axes[1,0].plot(final["x"]*1000,final["Y_"+sp],label=sp)
            axes[1,0].legend();axes[1,0].set(xlabel="x [mm]",ylabel="mass fraction")
        if manifest["smoke_only"]:verdict="SMOKE ONLY: no validation claim"
        elif status["initialize_only"]:verdict="INITIALIZATION ONLY: no propagation comparison"
        elif not status["completed"]:verdict="INCOMPLETE RUN"
        else:verdict="DIAGNOSTIC COMPARISON WITH PUBLISHED DG: no automatic validation pass; check setup identity, positivity and convergence"
        metrics["verdict"]=verdict
        summary["cases"][case]=metrics
        report += ["```json",json.dumps(clean(metrics),indent=2,allow_nan=False),"```",""]
        fig.suptitle("Direct comparison with published Ihme DG / "+case);fig.tight_layout()
        fig.savefig(folder/"paper_comparison.png",dpi=160);plt.close(fig)
        print(case.upper(),verdict)
    (root/"PAPER_REPORT.md").write_text("\n".join(report),encoding="utf-8")
    (root/"summary_paper.json").write_text(json.dumps(clean(summary),indent=2,allow_nan=False)+"\n")
    print("PAPER REPORT",root/"PAPER_REPORT.md")


if __name__=="__main__":main()
