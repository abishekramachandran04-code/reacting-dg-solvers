#!/usr/bin/env python3
"""Prepare 8^3 Q1 compressible/reacting inputs and run bounded SSPRK3 startup checks."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'verification/reference_suite'))
from common import launch, rows, save, sha, write_case
from verification.tgv.analyze import analyze
from verification.tgv.run import selected_cases


def prepare(family):
    args = SimpleNamespace(family=family, cells=8, degree=1, properties='cantera',
        gradients='conservative_chain_rule', flux='hllc', fluid_quadrature='gauss',
        fluid_gauss_points=3, chemistry_gauss_points=2, cfl=.15, diffusion_cfl=.5,
        br2_eta=4., dt_max_star=.001, end_star=.1, fixed_dt=None, smoke=False,
        snapshots=False, csv_snapshots=False, progress_every=10, history_every=1)
    case, plan = selected_cases(args)[0]
    case['Output']['directory'] = f'results/tgv/{plan["name"]}'
    path = ROOT/'cases/tgv'/f'{plan["name"]}.prm'
    write_case(path, case)
    return case, plan, path


def checked_launch(binary, case, plan, folder, ranks, binding):
    status = launch(binary, case, folder, ranks, bind_to=binding)
    assert status['completed'] and status['steps'] <= 15 and status['rejected_steps'] == 0
    config = json.loads((folder/'configuration.json').read_text())
    assert config['cells'] == 8**3 and config['degree'] == 1
    assert config['fluid_gauss_points_per_direction'] == 3
    assert config['chemistry_gauss_points_per_direction'] == 2
    assert config['property_model'] == 'cantera' and config['integrator'] == 'ssprk3'
    assert config['flux'] == 'hllc' and config['mass'] == 'exact'
    setup = dict(plan, final_time_s=float(case['Time']['final time']),
        end_time_star=float(case['Time']['final time'])/plan['flow_time_s'],
        actual_parameters=case, diagnostics=config['tgv_diagnostics'],
        references=json.loads((HERE/'references.json').read_text()),
        adaptations=json.loads((HERE/'manifest.json').read_text())['adaptations'],
        mechanism_sha256=sha(ROOT/case['Physics']['mechanism']))
    if 'profile' in case['Initial']:
        setup['profile_sha256'] = sha(ROOT/case['Initial']['profile'])
    save(folder/'tgv_setup.json', setup)
    _, _, analysis = analyze(folder)
    assert abs(analysis['relative_mass_change']) < 1e-10
    assert abs(analysis['relative_total_energy_change']) < 1e-10
    return status, analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--families', nargs='+', choices=('compressible','reacting'),
                        default=['compressible','reacting'])
    parser.add_argument('--binary', type=Path, default=ROOT/'build/reactive_euler_3d')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ranks', type=int, default=6)
    parser.add_argument('--mpi-bind-to', choices=('auto','none','core','hwthread'), default='core')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--no-plots', action='store_true',help='Skip automatic diagnostic/reference plots')
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error('Ranks must be positive')
    if not args.prepare_only and args.output is None:
        parser.error('--output is required for execution')
    if args.output is not None and args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose a new output directory')
    manifest = json.loads((HERE/'manifest.json').read_text())
    jobs = []
    for family in dict.fromkeys(args.families):
        case, plan, path = prepare(family)
        reference = next(row for row in manifest['cases'] if row['family'] == family)
        plan['flow_time_s'] = reference['flow_time_s']
        print(f'Prepared {path.relative_to(ROOT)}: fluid Gauss 3^3, chemistry Gauss 2^3', flush=True)
        if args.prepare_only:
            continue
        root = args.output/plan['name']
        # A three-step adaptive pilot measures the actual chemistry/transport
        # limits. A hard step cap and zero retries bound every solver invocation.
        pilot = deepcopy(case)
        pilot['Time'].update(dt='0', **{'dt max':'1e-13', 'final time':'3e-13',
                                      'max steps':'4', 'max retries':'0'})
        pilot['Output'].update(**{'every steps':'1'})
        pilot_status, _ = checked_launch(args.binary, pilot, plan, root/'pilot',
                                         args.ranks, args.mpi_bind_to)
        pilot_history = rows(root/'pilot/history.csv')[1:]
        bounds = [row[key] for row in pilot_history
                  for key in ('dt_advection','dt_diffusion','dt_chemistry')
                  if math.isfinite(row[key])]
        assert bounds and min(bounds) > 0
        # Stay below the combined advection/diffusion bound and the measured
        # chemistry bound; keep the same cap as the prepared startup input.
        cap = min(.001*plan['flow_time_s'], .25*min(bounds))
        test = deepcopy(case)
        # Leave a few summation ulps of margin so ten additions do not require
        # an eleventh, roundoff-sized final step.
        test['Time'].update(dt='0', **{'dt max':format(cap,'.17g'),
            'final time':format(10*cap*(1-1e-12),'.17g'), 'max steps':'15', 'max retries':'0'})
        test['Output'].update(**{'every steps':'1'})
        print(f'{family}: ten-step target, dt cap*={cap/plan["flow_time_s"]:.6g}', flush=True)
        status, analysis = checked_launch(args.binary, test, plan, root/'test',
                                          args.ranks, args.mpi_bind_to)
        history = rows(root/'test/history.csv')[1:]
        def interval(key):
            values = [row[key]/plan['flow_time_s'] for row in history]
            return [min(values),max(values)] if all(map(math.isfinite,values)) else None
        job = dict(family=family, parameter_file=str(path.relative_to(ROOT)),
            parameter_sha256=sha(path), folder=str(root/'test'),
            binary_sha256=sha(args.binary), ranks=args.ranks, pilot_status=pilot_status,
            status=status, analysis=analysis, dt_star=interval('dt'),
            dt_advection_star=interval('dt_advection'), dt_diffusion_star=interval('dt_diffusion'),
            dt_chemistry_star=interval('dt_chemistry'),
            note='Bounded startup check; no late-time stability, DNS or chemistry-quadrature convergence claim.')
        jobs.append(job)
        save(args.output/'startup_summary.json', jobs)
        print(json.dumps(job, indent=2), flush=True)
        if not args.no_plots:
            from verification.tgv.plots import postprocess_completed
            postprocess_completed(root/'test',root,[root/'test'])
            print(f'Diagnostic and reference plots saved to {root/"test/plots"}',flush=True)


if __name__ == '__main__':
    main()
