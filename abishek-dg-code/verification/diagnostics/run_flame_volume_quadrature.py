#!/usr/bin/env python3
"""Controlled p=1 flame experiment: current GLL vs Gauss fluid volume integration."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as diagnosis_run
from common import ROOT, read, save, sha


def table(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True))


def pressure_metrics(state):
    masks = {
        'all_samples': np.ones(len(state), dtype=bool),
        'cell_centres': np.isclose(state['xi'], .5),
        'endpoints': np.isclose(state['xi'], 0) | np.isclose(state['xi'], 1),
    }
    result = {}
    for region, region_mask in [
        ('domain', np.ones(len(state), dtype=bool)),
        ('flame_14_17_mm', (state['x'] >= .014) & (state['x'] <= .017)),
    ]:
        result[region] = {}
        for sampling, sampling_mask in masks.items():
            a = state[region_mask & sampling_mask]
            if not len(a):
                continue
            delta = a['p'] - 101325.
            result[region][sampling] = dict(
                min_Pa=float(delta.min()), max_Pa=float(delta.max()),
                max_abs_Pa=float(abs(delta).max()),
                max_x_mm=float(1000 * a['x'][np.argmax(delta)]),
                invalid_samples=int(np.count_nonzero(a['invalid'])),
            )
    return result


def analyze(output, mode):
    manifest = read(output / 'experiment.json')
    directories = {}
    for name in ['current', 'gauss']:
        case = read(output / name / 'manifest.json')['cases']['flame_p1_nodal']
        directories[name] = output / name / case.get('directory', 'flame_p1_nodal')
    summary = dict(mode=mode, cells=manifest['cells'], degree=1, projection='nodal',
        chemistry=f"{manifest['chemistry_gauss_points']}-point Gauss in both runs; Cantera unchanged",
        caveat='PeleC includes bulk viscosity and uses different fitted transport. This experiment isolates a DG quadrature change; reference agreement alone is not a validation gate.',
        checks={}, runs={})
    for file in ['projected.csv', 'initial.csv']:
        summary['checks'][file + '_identical'] = (
            (directories['current'] / file).read_bytes() == (directories['gauss'] / file).read_bytes())
    baseline = table(directories['current'] / 'frozen_rhs.csv')
    experiment = table(directories['gauss'] / 'frozen_rhs.csv')
    for key in ['cell', 'xi', 'component']:
        if not np.array_equal(baseline[key], experiment[key]):
            raise RuntimeError('Frozen RHS ordering differs: ' + key)
    summary['checks']['initial_chemistry_rhs_identical'] = bool(np.array_equal(
        baseline['chemistry'], experiment['chemistry']))
    summary['checks']['initial_chemistry_rhs_max_difference'] = float(np.max(abs(
        baseline['chemistry'] - experiment['chemistry'])))
    # Changing a volume integral must not create a change in the integral of
    # its conservative RHS. p=1 means are the averages of the two nodal values.
    for key in ['advection', 'diffusion']:
        delta = experiment[key] - baseline[key]
        nc = int(baseline['component'].max()) + 1
        per_component = np.array([delta[baseline['component'] == k].sum() * .03 / manifest['cells'] / 2
                                  for k in range(nc)])
        scale = max(1., .03 * float(np.max(abs(baseline[key]))), .03 * float(np.max(abs(experiment[key]))))
        summary['checks'][key + '_frozen_rhs_max_difference'] = float(np.max(abs(delta)))
        summary['checks'][key + '_integrated_rhs_difference'] = per_component.tolist()
        summary['checks'][key + '_relative_integral_difference'] = float(np.max(abs(per_component)) / scale)
        if summary['checks'][key + '_relative_integral_difference'] > 1.e-10:
            raise RuntimeError('Fluid quadrature changed the integrated conservative RHS: ' + key)
    for key in ['projected.csv_identical', 'initial.csv_identical', 'initial_chemistry_rhs_identical']:
        if not summary['checks'][key]:
            raise RuntimeError('Controlled experiment changed an excluded quantity: ' + key)
    for name, directory in directories.items():
        status = read(directory / 'status.json')
        if not status['completed']:
            raise RuntimeError('Incomplete case: ' + name)
        quadrature = read(directory / 'quadrature.json')
        expected = 2 if name == 'current' else manifest['gauss_points']
        if quadrature['fluid_points'] != expected or quadrature['chemistry_points'] != manifest['chemistry_gauss_points']:
            raise RuntimeError('Unexpected actual quadrature: ' + name)
        a = table(directory / 'initial.csv')
        b = table(directory / 'final.csv')
        entry = dict(status=status, quadrature=quadrature,
                     initial_pressure=pressure_metrics(a), final_pressure=pressure_metrics(b))
        if mode == 'full':
            if abs(status['time_s'] - 1.e-5) > 1.e-15:
                raise RuntimeError('Full case must reach 10 microseconds')
            ref = np.load(output / name / 'references/pelec_profiles.npz')
            centres = b[np.isclose(b['xi'], .5)]
            entry['PeleC_cell_centre_max_abs_error'] = {
                key: float(np.max(abs(centres[key] - np.interp(centres['x'], ref['final_x'], ref['final_' + key]))))
                for key in ['p', 'u', 'T']}
        else:
            if status['steps'] != 5:
                raise RuntimeError('Smoke must take exactly five timesteps')
            entry['note'] = 'Five-step execution check only; not compared with the 10-microsecond PeleC state.'
        momentum = read(output / name / 'momentum_summary.json')['flame_p1_nodal']
        entry['maximum_momentum_closure'] = momentum['maximum_closure']
        summary['runs'][name] = entry
    save(output / 'volume_quadrature_summary.json', summary)
    lines = ['# p=1 flame: fluid volume quadrature experiment', '',
             'Only advection/diffusion volume integration changes: current two-point GLL versus Gauss.',
             'Both runs use nodal projection, full mass, HLLC/LF fallback, BR2 eta=4, Aswin correction,',
             f"{manifest['chemistry_gauss_points']}-point Gauss chemistry, LSERK2 and adaptive min(advection,diffusion,chemistry) timesteps.",
             'CFL=0.15; diffusion and chemistry safety=0.5. Bulk viscosity remains zero in our solver.', '',
             'Projection and initial fields are byte-identical; the frozen initial chemistry RHS is identical.',
             'Both frozen fluid RHS differences have zero integrated contribution within the reported tolerance.', '',
             '| Rule | Steps | Wall [s] | Initial max p [Pa] | Final max p [Pa] |',
             '|---|---:|---:|---:|---:|']
    for name, entry in summary['runs'].items():
        initial = entry['initial_pressure']['flame_14_17_mm']['all_samples']['max_Pa']
        final = entry['final_pressure']['flame_14_17_mm']['all_samples']['max_Pa']
        lines.append(f"| {name} | {entry['status']['steps']} | {entry['status']['wall_s']:.3f} | {initial:.9g} | {final:.9g} |")
        print(f"QUADRATURE {name}: initial flame max={initial:.9g} Pa; final={final:.9g} Pa; steps={entry['status']['steps']}", flush=True)
    lines += ['', 'Pressure is relative to 101325 Pa. Extrema above include interior samples and both traces,',
              'not just support nodes. The JSON also separates endpoint and midpoint errors.', '',
              'Passing execution, bookkeeping and invariance checks does not assert that the pressure peak is fixed.',
              summary['caveat'], '']
    (output / 'VOLUME_QUADRATURE_REPORT.md').write_text('\n'.join(lines))
    if mode == 'full':
        html = ['<!doctype html><meta charset="utf-8"><title>p=1 volume quadrature</title>',
                '<style>body{font-family:system-ui;margin:24px}section{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{width:100%}</style>',
                '<h1>p=1 nodal: current GLL and Gauss fluid volume integration</h1>',
                '<p>10 microseconds. Each panel contains exactly two curves: PeleC and one DG run.</p>']
        for field in ['pressure', 'velocity']:
            for region in ['full', 'zoom']:
                html += [f'<h2>{field}: {region}</h2><section>']
                for name in ['current', 'gauss']:
                    image = f'{name}/nodal_pairs/{field}_{region}_p1_nodal.png'
                    html.append(f'<figure><figcaption>{name} fluid rule</figcaption><a href="{image}"><img src="{image}"></a></figure>')
                html.append('</section>')
        (output / 'index.html').write_text('\n'.join(html))
    print('EXPERIMENT RESULTS', output, flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['full', 'smoke'], default='full')
    p.add_argument('--ranks', type=int, default=4)
    p.add_argument('--cells', type=int)
    p.add_argument('--gauss-points', type=int, default=6)
    p.add_argument('--chemistry-gauss-points', type=int, default=0,
                   help='0 selects p+1=2 chemistry Gauss points; an explicit higher count remains available')
    p.add_argument('--build', type=Path, default=ROOT / 'build-cantera')
    p.add_argument('--output', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--analyze-only', action='store_true')
    args = p.parse_args(argv)
    if args.analyze_only:
        if args.output is None:
            p.error('--analyze-only needs --output')
        analyze(args.output.resolve(), read(args.output / 'experiment.json')['mode'])
        return 0
    cells = args.cells if args.cells is not None else (64 if args.mode == 'smoke' else 1024)
    chemistry_points=args.chemistry_gauss_points or 2
    if args.ranks < 1 or cells < max(2, args.ranks) or args.gauss_points < 2 or chemistry_points<2 or args.chemistry_gauss_points<0:
        p.error('Need at least one cell per rank and at least two Gauss points')
    binary = (args.build / 'reactive_balance_diagnostics').resolve()
    if not binary.is_file():
        p.error('Build reactive_balance_diagnostics first')
    output = (args.output or ROOT / 'verification/results' /
              f'flame_volume_quadrature_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    if output.exists() and not args.resume:
        p.error('Output exists: use a new path or --resume')
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(mode=args.mode, cells=cells, ranks=args.ranks, gauss_points=args.gauss_points,
                    binary_sha256=sha(binary), final_time_s=1.e-5, chemistry_gauss_points=chemistry_points)
    path = output / 'experiment.json'
    if path.exists() and read(path) != settings:
        p.error('Resume requires identical experiment settings and binary')
    save(path, settings)
    for rule in ['current', 'gauss']:
        campaign = output / rule
        command = ['--case', 'flame', '--mode', args.mode, '--ranks', str(args.ranks),
                   '--degrees', '1', '--projections', 'nodal', '--flame-cells', str(cells),
                   '--flame-time', '1e-5', '--flame-dt', '0', '--diagnostic-every-flame', '100',
                   '--chemistry-quadrature', 'gauss', '--chemistry-gauss-points', str(chemistry_points),
                   '--fluid-quadrature', rule, '--fluid-gauss-points', str(args.gauss_points),
                   '--frozen-fluid-probe', '--momentum-diagnostics',
                   '--build', str(args.build), '--output', str(campaign)]
        if args.resume and campaign.exists():
            command.append('--resume')
        print('EXPERIMENT', rule, f'fluid quadrature; chemistry fixed at {chemistry_points} Gauss points', flush=True)
        if diagnosis_run.main(command):
            raise RuntimeError('Diagnostic run failed: ' + rule)
    analyze(output, args.mode)
    return 0


if __name__ == '__main__':
    sys.exit(main())
