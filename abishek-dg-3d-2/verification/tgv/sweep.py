#!/usr/bin/env python3
"""Sequential low-Mach, nonreacting Cantera TGV mesh/degree sweep with plots."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from verification.tgv.run import selected_cases
from verification.tgv.analyze import analyze
from common import environment, rows, save, sha


def launcher_options(args, cells, degree, output):
    return ["--family", "low_mach", "--cells", str(cells), "--degree", str(degree),
            "--properties", "cantera", "--gradients", "conservative_chain_rule",
            '--correction',getattr(args,'correction','aswin'),
            '--fluid-quadrature',args.fluid_quadrature,'--fluid-gauss-points',str(args.fluid_gauss_points),
            '--chemistry-gauss-points',str(args.chemistry_gauss_points),
            "--flux", args.flux, "--ranks", str(args.ranks),
            "--end-star", str(args.end_star), "--cfl", str(args.cfl),
            "--diffusion-cfl", str(args.diffusion_cfl), "--br2-eta", str(args.br2_eta),
            "--dt-max-star", str(args.dt_max_star), "--progress-every", str(args.progress_every),
            "--binary", str(args.binary), "--output", str(output)]


def case_plan(args, cells, degree):
    options = argparse.Namespace(family="low_mach", flux=args.flux, cells=cells,
        degree=degree, smoke=False, br2_eta=args.br2_eta, properties="cantera",
        gradients="conservative_chain_rule", cfl=args.cfl, diffusion_cfl=args.diffusion_cfl,
        dt_max_star=args.dt_max_star, end_star=args.end_star, fixed_dt=None,
        snapshots=False, csv_snapshots=False, progress_every=args.progress_every)
    options.fluid_quadrature=args.fluid_quadrature
    options.fluid_gauss_points=args.fluid_gauss_points
    options.chemistry_gauss_points=args.chemistry_gauss_points
    options.correction=getattr(args,'correction','aswin')
    case, summary = selected_cases(options)[0]
    assert case["Physics"]["reacting"] == "false"
    return summary


def completed(folder, plan, binary_hash):
    data, rate, summary = analyze(folder)
    config = json.loads((folder / "configuration.json").read_text())
    setup = json.loads((folder / "tgv_setup.json").read_text())
    launch = json.loads((folder / "launch.json").read_text())
    for key, expected in (("property_model", "cantera"),
                          ("viscous_gradients", "conservative_chain_rule"),
                          ("degree", plan["degree"]), ("flux", plan["flux"])):
        if config[key] != expected:
            raise ValueError(f"{folder}: unexpected {key}")
    if config.get('correction','aswin')!=plan.get('correction','aswin'):
        raise ValueError(f'{folder}: unexpected correction')
    for key in ('fluid_quadrature','fluid_gauss_points_per_direction','chemistry_gauss_points_per_direction'):
        if config[key] != plan[key]:
            raise ValueError(f'{folder}: unexpected {key}')
    if (setup["actual_parameters"]["Physics"]["reacting"] != "false"
        or setup["cells_per_axis"] != plan["cells_per_axis"]
        or launch["binary_sha256"] != binary_hash
        or not math.isclose(summary["end_time_star"], plan["end_time_star"], rel_tol=1e-11)):
        raise ValueError(f"{folder}: run does not match this sweep")
    history = rows(folder / "history.csv")
    h = {key: np.array([row[key] for row in history]) for key in history[0]}
    tg = setup["actual_parameters"]["Taylor Green"]
    rho, velocity, length = (float(tg[key]) for key in
                            ("reference density", "velocity scale", "length scale"))
    scale = rho * velocity**3 / length
    summary.update(cells_per_axis=plan["cells_per_axis"], degree=plan["degree"],
        rejected_steps=json.loads((folder / "status.json").read_text())["rejected_steps"],
        wall_seconds=float(h["wall_seconds"][-1]),
        enstrophy_star_peak=float(data["enstrophy_star"].max()),
        enstrophy_peak_time_star=float(data["time_star"][np.argmax(data["enstrophy_star"])]))
    return dict(folder=folder, plan=plan, data=data, rate=rate, history=h,
                dissipation_scale=scale, velocity_scale=velocity, summary=summary)


def plot_records(records, output):
    from verification.tgv.plots import plot_records as shared_plot_records
    return shared_plot_records(records, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cells", type=int, nargs="+", choices=(8, 16, 32), default=[8, 16, 32])
    parser.add_argument("--degrees", type=int, nargs="+", choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--flux", choices=("lf", "hllc"), default="lf")
    parser.add_argument('--correction',choices=('aswin','ching'),default='aswin')
    parser.add_argument('--fluid-quadrature',choices=('gll','gauss'),default='gauss')
    parser.add_argument('--fluid-gauss-points',type=int,default=0,help='0 selects fluid 2p+4 per direction')
    parser.add_argument('--chemistry-gauss-points',type=int,default=0,help='0 retains chemistry p+1 per direction')
    parser.add_argument("--end-star", type=float, default=20.)
    parser.add_argument("--cfl", type=float, default=.8)
    parser.add_argument("--diffusion-cfl", type=float, default=.5)
    parser.add_argument("--br2-eta", type=float, default=2.)
    parser.add_argument("--dt-max-star", type=float, default=.01)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--binary", type=Path, default=ROOT/"build/reactive_euler_3d")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse completed cases; retain incomplete attempts and retry them")
    parser.add_argument("--plot-only", action="store_true", help="Replot completed cases in this sweep; never launch a run")
    args = parser.parse_args()
    if args.ranks < 1 or args.progress_every < 1 or not all(math.isfinite(v) and v > 0 for v in
            (args.end_star, args.cfl, args.diffusion_cfl, args.br2_eta, args.dt_max_star)) or args.diffusion_cfl > 1:
        parser.error("Ranks, output cadence and time/CFL values must be positive; diffusion CFL <= 1")
    if len(set(args.cells)) != len(args.cells) or len(set(args.degrees)) != len(args.degrees):
        parser.error("Repeated mesh sizes/degrees are not supported")
    args.binary, args.output = args.binary.resolve(), args.output.resolve()
    plans = [case_plan(args, n, p) for n in sorted(args.cells) for p in sorted(args.degrees)]
    if args.dry_run:
        print(json.dumps(plans, indent=2))
        return
    # Fail before starting expensive jobs if plotting dependencies are unavailable.
    import matplotlib
    matplotlib.use("Agg")
    binary_hash = sha(args.binary)
    settings = dict(cells=sorted(args.cells), degrees=sorted(args.degrees), flux=args.flux,
        ranks=args.ranks, end_star=args.end_star, cfl=args.cfl, diffusion_cfl=args.diffusion_cfl,
        br2_eta=args.br2_eta, dt_max_star=args.dt_max_star, progress_every=args.progress_every,
        binary_sha256=binary_hash, property_model="cantera", reacting=False,
        fluid_quadrature=args.fluid_quadrature,fluid_gauss_points=args.fluid_gauss_points,
        chemistry_gauss_points=args.chemistry_gauss_points,
        viscous_gradients="conservative_chain_rule", integrator="ssprk3")
    if args.correction!='aswin': settings['correction']=args.correction
    manifest_path = args.output/"sweep.json"
    if manifest_path.exists():
        if not (args.resume or args.plot_only):
            parser.error("Output already exists; choose another directory or use --resume/--plot-only")
        manifest = json.loads(manifest_path.read_text())
        if manifest["settings"] != settings:
            parser.error("Sweep settings/binary differ; use the original options or choose a new output directory")
    else:
        if args.plot_only or (args.output.exists() and any(args.output.iterdir())):
            parser.error("Expected a new empty output directory, or an existing sweep.json")
        args.output.mkdir(parents=True, exist_ok=True)
        manifest = dict(settings=settings, cases=[dict(plan=plan, status="pending", attempts=[]) for plan in plans])
    # A second invocation must not retry an attempt that is still running.
    import fcntl
    with (args.output/"sweep.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This sweep is already running")
        records = []
        save(manifest_path, manifest)
        for index, job in enumerate(manifest["cases"], 1):
            plan = job["plan"]
            # A completed solver may have outlived an interrupted Python wrapper.
            folder = None
            if job["attempts"]:
                candidate = args.output/job["attempts"][-1]/plan["name"]
                if (candidate/"status.json").exists() and (candidate/"tgv_setup.json").exists():
                    if json.loads((candidate/"status.json").read_text())["completed"]:
                        folder = candidate
            if folder is None and args.plot_only:
                continue
            if folder is None:
                attempt = Path(f"n{plan['cells_per_axis']}_p{plan['degree']}")/f"attempt_{len(job['attempts'])+1:02d}"
                destination = args.output/attempt
                destination.mkdir(parents=True, exist_ok=False)
                job["attempts"].append(attempt.as_posix())
                job["status"] = "running"
                save(manifest_path, manifest)
                print(f"[{index}/{len(plans)}] Running {plan['cells_per_axis']}^3 p={plan['degree']} to t*={args.end_star:g}", flush=True)
                print(f"  Solver log: {destination/plan['name']/'run.log'}", flush=True)
                start = time.monotonic()
                try:
                    with (destination/"launcher.log").open("w") as log:
                        subprocess.run([sys.executable, str(HERE/"run.py"),
                            *launcher_options(args, plan["cells_per_axis"], plan["degree"], destination)],
                            cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError:
                    job["status"] = "incomplete"
                    solver_folder = destination/plan["name"]
                    status_file = solver_folder/"status.json"
                    status = json.loads(status_file.read_text()) if status_file.exists() else {}
                    job["failure"] = status
                    save(manifest_path, manifest)
                    reason = status.get("error") or "Launcher or solver exited unsuccessfully"
                    when = float(status.get("time", 0))*plan["end_time_star"]/plan["final_time_s"]
                    detail = ""
                    solver_log = solver_folder/"run.log"
                    if solver_log.exists():
                        retries = [line for line in solver_log.read_text(errors="replace").splitlines()
                                   if line.startswith("Retry at ")]
                        if retries:
                            detail = "\nLast rejection: " + retries[-1]
                    raise SystemExit(f"{plan['cells_per_axis']}^3 p={plan['degree']} failed at t*={when:.8g}: "
                                     f"{reason}{detail}\nSolver log: {solver_log}\n"
                                     f"Launcher log: {destination/'launcher.log'}") from None
                except KeyboardInterrupt:
                    job["status"] = "incomplete"
                    save(manifest_path, manifest)
                    raise
                job["process_wall_seconds"] = time.monotonic()-start
                folder = destination/plan["name"]
            record = completed(folder, plan, binary_hash)
            records.append(record)
            job.update(status="completed", folder=str(folder.relative_to(args.output)), summary=record["summary"])
            save(manifest_path, manifest)
            print(f"  Solver complete in {record['summary']['wall_seconds']:.2f} s; generating plots...",flush=True)
            expected=('kinetic_energy.png','enstrophy.png','dissipation.png','thermodynamics.png',
                      'timestepping.png','conservation.png')
            if args.plot_only or not all((folder/'plots'/name).is_file() for name in expected):
                plot_records([record], folder/"plots")
            if len(records)==1:
                import shutil
                (args.output/'plots').mkdir(exist_ok=True)
                for name in expected:
                    shutil.copy2(folder/'plots'/name,args.output/'plots'/name)
            else:
                plot_records(records, args.output/"plots")
            summaries = [r["summary"] for r in records]
            save(args.output/"summary.json", summaries)
            with (args.output/"summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
                writer.writeheader()
                writer.writerows(summaries)
            print(f"[{index}/{len(plans)}] Complete: {record['summary']['steps']} steps; "
                  f"{record['summary']['rejected_steps']} rejected. Plots: {args.output/'plots'}", flush=True)
        if not records:
            parser.error("No completed cases are available to plot")
        print(f"Analyzed {len(records)} completed cases. Summary: {args.output/'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
