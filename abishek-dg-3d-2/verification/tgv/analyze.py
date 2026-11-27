#!/usr/bin/env python3
"""Analyze TGV startup/benchmark histories; optional static comparison plots."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification/reference_suite"))
from common import rows, save


def analyze(folder):
    folder = Path(folder)
    status = json.loads((folder / "status.json").read_text())
    config = json.loads((folder / "configuration.json").read_text())
    history, flow = rows(folder / "history.csv"), rows(folder / "tgv_history.csv")
    if not status["completed"] or config["integrator"] != "ssprk3" or len(flow) < 2:
        raise ValueError("Expected a completed SSPRK3 TGV run with at least two diagnostic records")
    data = {key: np.array([r[key] for r in flow]) for key in flow[0]}
    if any(not np.all(np.isfinite(x)) for x in data.values()) or not np.all(np.diff(data["time_star"]) > 0):
        raise ValueError("Nonfinite or unordered diagnostics")
    if data["rho_min"].min() <= 0 or data["T_min"].min() <= 0 or data["kinetic_energy"].min() <= 0:
        raise ValueError("Nonphysical TGV state")
    if any(r[k] != 0 for r in history for k in ("newton_iterations", "gmres_iterations", "preconditioner_builds", "chemistry_linear_solves")):
        raise ValueError("Unexpected implicit work")
    dK = np.gradient(data["kinetic_energy_star"], data["time_star"], edge_order=2 if len(flow) > 2 else 1)
    rate = -dK
    budget = data["pressure_dilatation_star"] - data["viscous_dissipation_star"] - dK
    import csv
    with (folder / "tgv_rates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_star", "kinetic_decay_rate_star", "viscous_dissipation_star", "pressure_dilatation_star", "budget_residual_star"))
        writer.writerows(zip(data["time_star"], rate, data["viscous_dissipation_star"], data["pressure_dilatation_star"], budget))
    initial, final = history[0], history[-1]
    result = dict(completed=True, integrator="ssprk3", flux=config["flux"], steps=status["steps"],
        end_time_star=float(data["time_star"][-1]), kinetic_energy_star_initial=float(data["kinetic_energy_star"][0]),
        kinetic_energy_star_final=float(data["kinetic_energy_star"][-1]), max_mach=float(data["max_mach"].max()),
        maximum_temperature_K=float(data["T_max"].max()), minimum_temperature_K=float(data["T_min"].min()),
        maximum_mean_heat_release_W_m3=float(data["mean_heat_release"].max()),
        relative_mass_change=(final["integral_rho"]-initial["integral_rho"])/abs(initial["integral_rho"]),
        relative_total_energy_change=(final["integral_rhoE"]-initial["integral_rhoE"])/max(1e-30,abs(initial["integral_rhoE"])),
        implicit_iterations=0, diagnostic_records=len(flow),
        derivative_note="Finite-difference rate/budget estimates; very short smoke windows can be roundoff dominated.")
    if 'enstrophy_lifted_star' in data:
        required=('enstrophy_lifting_self_star','enstrophy_lifting_cross_star',
                  'enstrophy_density_weighted_star','enstrophy_lifted_density_weighted_star')
        if any(key not in data for key in required):
            raise ValueError('Incomplete lifted-enstrophy diagnostic schema')
        defect=data['enstrophy_lifted_star']-data['enstrophy_star']-data[required[0]]-data[required[1]]
        scale=max(1.,*(float(np.max(np.abs(data[key]))) for key in
                       ('enstrophy_star','enstrophy_lifted_star',required[0],required[1])))
        if np.max(np.abs(defect)) > 5e-11*scale:
            raise ValueError('Enstrophy lifting decomposition does not close')
        peak=int(np.argmax(data['enstrophy_lifted_star']))
        result.update(enstrophy_lifted_star_peak=float(data['enstrophy_lifted_star'][peak]),
            enstrophy_lifted_peak_time_star=float(data['time_star'][peak]),
            enstrophy_lifting_identity_max_absolute_error=float(np.max(np.abs(defect))),
            enstrophy_lifting_cross_min_star=float(data[required[1]].min()),
            enstrophy_lifting_cross_max_star=float(data[required[1]].max()),
            gradient_diagnostics=config.get('tgv_diagnostics',{}))
    elif config.get('tgv_diagnostics',{}).get('schema_version',1)>=2:
        raise ValueError('Configuration declares lifted diagnostics but history lacks them')
    save(folder / "tgv_analysis.json", result)
    return data, rate, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--plot", type=Path, help="Optional PNG comparison figure; requires matplotlib")
    parser.add_argument('--plots-dir', type=Path, help='Write all TGV diagnostic figures without a solver run')
    args = parser.parse_args()
    results = [(folder, *analyze(folder)) for folder in args.folders]
    if args.plots_dir:
        from verification.tgv.plots import load_record, plot_records
        plot_records([load_record(folder, (data, rate, summary)) for folder, data, rate, summary in results],
                     args.plots_dir)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for folder, data, rate, summary in results:
            label = folder.name
            axes[0, 0].plot(data["time_star"], data["kinetic_energy_star"], label=label)
            axes[0, 1].plot(data["time_star"], rate, label=label+" decay")
            axes[0, 1].plot(data["time_star"], data["viscous_dissipation_star"], "--", label=label+" viscous")
            axes[1, 0].plot(data["time_star"], data["enstrophy_star"], '--', label=label+' raw')
            if 'enstrophy_lifted_star' in data:
                axes[1, 0].plot(data['time_star'], data['enstrophy_lifted_star'], label=label+' lifted')
                axes[0, 1].plot(data['time_star'], data['viscous_dissipation_lifted_star'], ':', label=label+' lifted viscous')
            axes[1, 1].plot(data["time_star"], data["T_max"], label=label)
        for ax, title in zip(axes.flat, ("Kinetic energy", "Energy rates", "Enstrophy", "Maximum temperature [K]")):
            ax.set_title(title); ax.set_xlabel("t U0 / L0"); ax.grid(alpha=.25); ax.legend(fontsize=7)
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=180); plt.close(fig)
    print(json.dumps([r[-1] for r in results], indent=2))


if __name__ == "__main__":
    main()
