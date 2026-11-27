#!/usr/bin/env python3
"""Check fixed stepping, incomplete-run status and rejection of obsolete settings."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification/reference_suite"))
from common import ROOT, environment, read_case, write_case, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/reactive_euler_3d")
    parser.add_argument("--output", type=Path, default=ROOT / "build/cli_tests")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    base, checks = read_case(ROOT / "cases/smoke.prm"), []
    base['Time'].update(**{'max steps':'3','max retries':'0'})

    def run(name, case, expected, extra=()):
        folder = (args.output / name).resolve()
        folder.mkdir()
        case.setdefault("Output", {})["directory"] = str(folder)
        write_case(folder / "input.prm", case)
        with (folder / "run.log").open("w") as log:
            result = subprocess.run([str(args.binary.resolve()), str(folder / "input.prm"), *extra],
                cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != expected:
            raise AssertionError(f"Unexpected exit code for {name}: {result.returncode}")
        checks.append(dict(check=name, exit_code=result.returncode, passed=True))
        return folder

    case = copy.deepcopy(base)
    case["Time"]["dt max"] = "1e-12"
    folder = run("fixed_dt_bypasses_adaptive_cap", case, 0)
    status = json.loads((folder / "status.json").read_text())
    if not status["completed"] or status["steps"] != 3:
        raise AssertionError("Fixed timestep was capped by adaptive dt max")
    if json.loads((folder/'configuration.json').read_text())['correction']!='aswin':
        raise AssertionError('Default correction must remain Aswin')
    for integrator in ('lserk2','ssprk3','imex_cd','imex_c'):
        case=copy.deepcopy(base)
        case.setdefault('Numerics',{})['correction']='ching'
        case['Time']['integrator']=integrator
        folder=run('ching_'+integrator,case,0)
        config=json.loads((folder/'configuration.json').read_text())
        stats=json.loads((folder/'correction_statistics.json').read_text())
        status=json.loads((folder/'status.json').read_text())
        if (config['correction']!='ching' or not config['correction_preserves_precorrection_means']
            or config['correction_entropy_limiter'] or config['correction_changes_stage_organization']
            or config['br2_flux_switching'] or config['paper_full_scheme_reproduced']
            or stats['clipped_nodes']!=0 or status['steps']!=3):
            raise AssertionError('Ching selection, scope or clipping statistics are inconsistent')
    case=copy.deepcopy(base)
    folder=run('ching_executable_option',case,0,('--correction','ching'))
    if json.loads((folder/'configuration.json').read_text())['correction']!='ching':
        raise AssertionError('Executable correction override was ignored')
    run('reject_unknown_correction_option',case,1,('--correction','unknown'))
    case = copy.deepcopy(base)
    case.setdefault("Numerics", {})["flux"] = "lf"
    case["Time"]["integrator"] = "ssprk3"
    case["Output"].update(snapshots="false", **{"csv snapshots": "false", "history every steps": "2"})
    folder = run("lf_history_only", case, 0)
    configuration = json.loads((folder / "configuration.json").read_text())
    if configuration["flux"] != "lf" or list(folder.glob("*.vtu")) or (folder / "final.csv").exists():
        raise AssertionError("LF selector/history-only output configuration was ignored")
    if len((folder / "history.csv").read_text().splitlines()) != 4:
        raise AssertionError("History cadence omitted initial/final or intermediate record")
    case = copy.deepcopy(base)
    case['Physics'].update(**{'property model':'constant','reacting':'false'})
    folder = run('constant_properties_nonreacting', case, 0)
    config = json.loads((folder/'configuration.json').read_text())
    if config['property_model']!='constant' or config['constant_properties']['gamma']<=1:
        raise AssertionError('Constant material model was not recorded')
    case = copy.deepcopy(base)
    case['Physics']['property model']='constant'
    run('reject_reacting_constant_properties', case, 1)
    case=copy.deepcopy(base)
    case.setdefault('Numerics',{})['viscous gradients']='nodal_primitive'
    folder=run('nodal_primitive_parameter',case,0)
    if json.loads((folder/'configuration.json').read_text())['viscous_gradients']!='nodal_primitive':
        raise AssertionError('Primitive gradient parameter was ignored')
    case=copy.deepcopy(base)
    folder=run('nodal_primitive_executable_option',case,0,('--viscous-gradients','nodal_primitive'))
    if json.loads((folder/'configuration.json').read_text())['viscous_gradients']!='nodal_primitive':
        raise AssertionError('Primitive gradient executable option was ignored')
    run('reject_unknown_gradient_option',case,1,('--viscous-gradients','unknown'))
    case=copy.deepcopy(base)
    case.setdefault('Numerics',{}).update(**{'fluid quadrature':'gauss',
        'fluid gauss points':'3','chemistry quadrature':'gauss','chemistry gauss points':'4'})
    folder=run('independent_gauss_parameters',case,0)
    config=json.loads((folder/'configuration.json').read_text())
    if (config['fluid_gauss_points_per_direction']!=3 or
        config['chemistry_gauss_points_per_direction']!=4 or config['chemistry_point_coordinates']):
        raise AssertionError('Independent quadrature parameters were ignored')
    case=copy.deepcopy(base)
    folder=run('gauss_executable_options',case,0,('--fluid-gauss-points','3',
        '--chemistry-gauss-points','4','--viscous-gradients','nodal_primitive'))
    config=json.loads((folder/'configuration.json').read_text())
    if (config['fluid_quadrature']!='gauss' or config['fluid_gauss_points_per_direction']!=3 or
        config['chemistry_gauss_points_per_direction']!=4 or config['viscous_gradients']!='nodal_primitive'):
        raise AssertionError('Executable quadrature override was ignored')
    folder=run('automatic_fluid_gauss',copy.deepcopy(base),0,('--fluid-quadrature','gauss'))
    if json.loads((folder/'configuration.json').read_text())['fluid_gauss_points_per_direction']!=6:
        raise AssertionError('Automatic fluid Gauss count must be 2p+4')
    for name,extra in [('underintegrated_fluid',('--fluid-gauss-points','1')),
                       ('underintegrated_chemistry',('--chemistry-gauss-points','1')),
                       ('negative_gauss',('--fluid-gauss-points','-1')),
                       ('noninteger_gauss',('--chemistry-gauss-points','2.5')),
                       ('invalid_fluid_rule',('--fluid-quadrature','bad'))]:
        run('reject_'+name,copy.deepcopy(base),1,extra)
    case = copy.deepcopy(base)
    case["Time"]["max steps"] = "1"
    folder = run("max_steps_is_incomplete", case, 1)
    status = json.loads((folder / "status.json").read_text())
    if status["completed"] or "Maximum step count" not in status["error"]:
        raise AssertionError("Incomplete solve was reported complete")
    for section, key, value in (("Numerics", "initial projection", "l2"),
            ("Numerics", "mass", "lobatto"), ("Numerics", "correction", "aswin_nodal"),
            ("Numerics", "chemistry quadrature", "gll"), ("Time", "integrator", "lserk4")):
        case = copy.deepcopy(base)
        case.setdefault(section, {})[key] = value
        run(f"reject_{key.replace(' ', '_')}_{value}", case, 1)
    save(args.output / "checks.json", checks)
    print(f"{len(checks)} CLI checks passed.")


if __name__ == "__main__":
    main()
