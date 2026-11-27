#!/usr/bin/env python3
"""Run selected SSPRK3 TGV cases, or inspect their setup with --dry-run."""
import argparse
import json
import math
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification/reference_suite"))
from common import launch, read_case, rows, save, sha


def selected_cases(args):
    manifest = json.loads((HERE / "manifest.json").read_text())
    if sha(ROOT / "cases/LiDryer.yaml") != manifest["source_mechanism_sha256"]:
        raise ValueError("Pinned source mechanism changed")
    if sha(ROOT / "cases/tgv/air.yaml") != manifest["inert_air_sha256"]:
        raise ValueError("Prepared air mechanism changed; rerun prepare.py")
    if sha(HERE / "data/reacting_profile.csv") != manifest["reacting_profile"]["profile_sha256"]:
        raise ValueError("Prepared reacting profile changed; rerun prepare.py")
    fluxes = ("lf", "hllc") if args.flux == "both" else (args.flux,)
    cases = []
    for flux in fluxes:
        template = next(row for row in manifest["cases"] if row["family"] == args.family
                        and row["cells_per_axis"] == (64 if args.cells == 64 else 32)
                        and row["flux"] == (flux if args.family == "low_mach" else "hllc"))
        path = ROOT / template["parameter_file"]
        if sha(path) != template["parameter_sha256"]:
            raise ValueError(f"Prepared case changed: {path}; edit a copied case or regenerate")
        case = read_case(path)
        n, degree = (8, 1) if args.smoke else (args.cells, args.degree)
        case["Mesh"].update(cells=f"{n},{n},{n}", degree=str(degree))
        case["Physics"]["br2 eta"] = str(args.br2_eta)
        case["Physics"]["property model"] = args.properties
        case["Numerics"]["flux"] = flux
        case["Numerics"]["viscous gradients"] = args.gradients
        correction=getattr(args,'correction','aswin')
        if correction not in ('aswin','ching'): raise ValueError('Correction must be aswin or ching')
        case['Numerics']['correction']=correction
        fluid_rule = getattr(args, 'fluid_quadrature', 'gll')
        fluid_points = getattr(args, 'fluid_gauss_points', 0)
        chemistry_points = getattr(args, 'chemistry_gauss_points', 0)
        if fluid_rule == 'gll' and fluid_points:
            raise ValueError('Positive fluid Gauss points require --fluid-quadrature gauss')
        nf = (fluid_points or 2*degree+4) if fluid_rule == 'gauss' else 0
        nc = chemistry_points or degree+1
        if (nf and nf < degree+1) or nc < degree+1 or max(nf,nc)>32 or min(fluid_points,chemistry_points)<0:
            raise ValueError('Gauss counts must be at least degree+1 and at most 32 per direction')
        case['Numerics'].update(**{'fluid quadrature':fluid_rule,'fluid gauss points':str(fluid_points),
            'chemistry quadrature':'gauss','chemistry gauss points':str(chemistry_points)})
        case["Time"]["integrator"] = "ssprk3"
        case["Time"].update(cfl=str(args.cfl), **{
            "diffusion cfl": str(args.diffusion_cfl),
            "dt max": format(args.dt_max_star*template["flow_time_s"], ".17g")})
        if args.end_star is not None:
            case["Time"]["final time"] = format(args.end_star*template["flow_time_s"], ".17g")
        if args.fixed_dt is not None:
            case["Time"]["dt"] = format(args.fixed_dt, ".17g")
        if args.smoke:
            case["Time"].update(dt="1e-13", **{"final time": "3e-13", "dt max": "1e-13",
                "max steps": "3", "max retries": "0"})
            case["Output"].update(**{"history every steps": "1", "every steps": "3"})
        case["Output"].update(snapshots=str(args.snapshots or args.csv_snapshots).lower(),
                              **{"csv snapshots": str(args.csv_snapshots).lower()})
        if not args.smoke:
            case['Output']['every steps']=str(args.progress_every)
            case['Output']['history every steps']=str(getattr(args, 'history_every', 10))
        components, scalar = template["components"], n**3*(degree+1)**3
        name = f"{args.family}_{flux}_{n}_p{degree}" + ("_smoke" if args.smoke else "")
        if correction!='aswin': name+='_'+correction
        summary = dict(name=name, family=args.family, flux=flux, property_model=args.properties,
            correction=correction,
            viscous_gradients=args.gradients,
            fluid_quadrature=fluid_rule,fluid_gauss_points_per_direction=nf,
            chemistry_gauss_points_per_direction=nc,
            fluid_points_per_cell=(nf or max(2,degree+1))**3,
            fluid_points_per_face=(nf or max(2,degree+1))**2,
            chemistry_points_per_cell=nc**3,
            integrator="ssprk3", cells_per_axis=n,
            degree=degree, scalar_dofs=scalar, conservative_dofs=components*scalar,
            coefficient_storage_lower_bound_GiB=8*components*scalar*8/2**30,
            implicit_stage_storage="not allocated by SSPRK3", final_time_s=float(case["Time"]["final time"]),
            end_time_star=float(case["Time"]["final time"])/template["flow_time_s"],
            reference_mach=template["mach_reference"], reference_reynolds=template["reynolds_reference"],
            note="Memory figure excludes containers, face caches, MPI buffers, output and library overhead.")
        cases.append((case, summary))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("low_mach", "compressible", "reacting"), required=True)
    parser.add_argument("--cells", type=int, choices=(4, 8, 16, 32, 64), default=32)
    parser.add_argument("--degree", type=int, choices=range(0, 7), default=1)
    parser.add_argument("--properties", choices=("cantera", "constant"), default="cantera")
    parser.add_argument("--gradients",choices=("conservative_chain_rule","nodal_primitive"),default="conservative_chain_rule")
    parser.add_argument('--correction',choices=('aswin','ching'),default='aswin',
                        help='Aswin clipping (default), or Ching-based conservative positivity limiter')
    parser.add_argument('--fluid-quadrature',choices=('gll','gauss'),default='gll')
    parser.add_argument('--fluid-gauss-points',type=int,default=0,
                        help='Per direction; 0 selects 2p+4 when fluid quadrature is Gauss')
    parser.add_argument('--chemistry-gauss-points',type=int,default=0,
                        help='Per direction; 0 retains p+1 Gauss chemistry points')
    parser.add_argument("--flux", choices=("lf", "hllc", "both"))
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument('--mpi-bind-to', choices=('auto','none','core','hwthread'), default='auto',
                        help='Default auto: bind to cores when ranks fit the detected physical core count')
    parser.add_argument("--binary", type=Path, default=ROOT / "build/reactive_euler_3d")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--end-star", type=float, default=20., help="Target convective time (default: 20)")
    parser.add_argument("--fixed-dt", type=float)
    parser.add_argument("--cfl", type=float, help="Default: 0.8 for low-Mach, 0.15 otherwise")
    parser.add_argument("--diffusion-cfl", type=float, default=.5)
    parser.add_argument("--br2-eta", type=float, help="Default: 2 for low-Mach, 4 otherwise")
    parser.add_argument("--dt-max-star", type=float, default=.01)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument('--history-every', type=int, default=10,
                        help='Full TGV diagnostics interval in steps (default: 10)')
    parser.add_argument("--smoke", action="store_true", help="Three tiny fixed steps on 8^3 cells, not a benchmark")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument('--no-plots', action='store_true', help='Skip automatic plots after completion')
    parser.add_argument("--snapshots", action="store_true", help="Enable VTU/PVTU snapshots")
    parser.add_argument("--csv-snapshots", action="store_true", help="Also enable global nodal CSV output")
    args = parser.parse_args()
    if args.properties=='constant' and args.family=='reacting':
        parser.error('Constant properties are available only for nonreacting cases')
    if args.progress_every<1 or args.history_every<1: parser.error('Output intervals must be positive')
    if args.cfl is None: args.cfl=.8 if args.family=='low_mach' else .15
    if args.br2_eta is None: args.br2_eta=2. if args.family=='low_mach' else 4.
    if not all(math.isfinite(v) and v>0 for v in
               (args.cfl,args.diffusion_cfl,args.br2_eta,args.dt_max_star)) or args.diffusion_cfl>1:
        parser.error('CFL, BR2 eta and timestep cap must be positive; diffusion CFL must be <=1')
    args.flux = args.flux or ("both" if args.family == "low_mach" else "hllc")
    if args.ranks < 1 or (args.end_star is not None and (not math.isfinite(args.end_star) or args.end_star <= 0)) or (args.fixed_dt is not None and (not math.isfinite(args.fixed_dt) or args.fixed_dt <= 0)):
        parser.error("Ranks, requested time and fixed dt must be positive")
    if not args.dry_run and args.output is None:
        parser.error("--output is required for execution")
    selected = selected_cases(args)
    if args.dry_run:
        print(json.dumps([summary for _, summary in selected], indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "runs.json").exists():
        parser.error("Choose a new output directory")
    jobs = []
    for case, summary in selected:
        folder = args.output / summary["name"]
        print(json.dumps(summary), flush=True)
        status = launch(args.binary, case, folder, args.ranks, bind_to=args.mpi_bind_to)
        manifest = json.loads((HERE / "manifest.json").read_text())
        setup = dict(summary, references=json.loads((HERE / "references.json").read_text()),
            adaptations=manifest["adaptations"], actual_parameters=case,
            mechanism_sha256=sha(ROOT / case["Physics"]["mechanism"]))
        configuration=json.loads((folder/'configuration.json').read_text())
        if 'tgv_diagnostics' in configuration:
            setup['diagnostics']=configuration['tgv_diagnostics']
        if "profile" in case["Initial"]:
            setup["profile_sha256"] = sha(ROOT / case["Initial"]["profile"])
        save(folder / "tgv_setup.json", setup)
        history = rows(folder / "history.csv")
        if any(row[key] != 0 for row in history for key in ("newton_iterations", "gmres_iterations", "preconditioner_builds", "chemistry_linear_solves")):
            raise AssertionError("SSPRK3 TGV unexpectedly used an implicit solver")
        jobs.append(dict(summary, folder=str(folder.resolve()), **status))
        save(args.output / "runs.json", jobs)
        if not args.no_plots:
            from verification.tgv.plots import postprocess_completed
            postprocess_completed(folder, args.output, [job['folder'] for job in jobs])
            print(f"Plots saved to {folder/'plots'}", flush=True)


if __name__ == "__main__":
    main()
