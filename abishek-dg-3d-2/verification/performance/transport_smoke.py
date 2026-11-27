#!/usr/bin/env python3
"""Bounded transport timing/correctness smoke; never more than 15 time steps."""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'verification/reference_suite'))
from common import launch, read_case, rows, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT/'build/reactive_euler_3d')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cells', type=int, choices=(4, 8, 16), default=16)
    parser.add_argument('--degree', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--properties', choices=('constant', 'cantera'), default='constant')
    parser.add_argument('--gradients', choices=('conservative_chain_rule', 'nodal_primitive'), default='conservative_chain_rule')
    parser.add_argument('--ranks', type=int, choices=(1, 2, 4, 6, 8), default=8)
    parser.add_argument('--steps', type=int, choices=range(1, 16), default=10)
    parser.add_argument('--fields', action='store_true')
    parser.add_argument('--mpi-bind-to', choices=('auto','none','core','hwthread'), default='none')
    parser.add_argument('--adaptive', action='store_true', help='Exercise CFL preparation, capped at the same dt')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'verification/tgv/manifest.json').read_text())
    reference = next(c for c in manifest['cases'] if c['name'] == 'low_mach_lf_32')
    case = read_case(ROOT/reference['parameter_file'])
    case['Mesh'].update(cells=','.join([str(args.cells)]*3), degree=str(args.degree))
    case['Physics'].update(**{'reacting':'false', 'property model':args.properties, 'br2 eta':'2'})
    case['Numerics'].update(**{'flux':'lf', 'viscous gradients':args.gradients,
        'fluid quadrature':'gauss', 'fluid gauss points':str({1:3, 2:4, 3:6}[args.degree]),
        'chemistry quadrature':'gauss', 'chemistry gauss points':str(args.degree+1)})
    dt = reference['flow_time_s']*.001
    case['Time'].update(integrator='ssprk3', dt=format(dt,'.17g'),
        **{'final time':format(args.steps*dt,'.17g'), 'max steps':str(args.steps), 'max retries':'0'})
    if args.adaptive:
        case['Time'].update(dt='0', cfl='.8', **{'dt max':format(dt,'.17g'), 'max steps':'15'})
    case['Output'].update(snapshots=str(args.fields).lower(), **{'csv snapshots':str(args.fields).lower(),
        'history every steps':'1', 'every steps':str(args.steps)})
    status = launch(args.binary, case, args.output, args.ranks, bind_to=args.mpi_bind_to)
    history = rows(args.output/'history.csv')
    samples = [r['step_seconds'] for r in history if r['step'] > min(2,args.steps-1)]
    result = dict(cells=args.cells, degree=args.degree, properties=args.properties,
        gradients=args.gradients, ranks=args.ranks, steps=args.steps, dt_star=.001,
        mpi_binding=args.mpi_bind_to,
        adaptive=args.adaptive,
        median_step_seconds=statistics.median(samples), status=status,
        note='At most 15 fixed steps. Initial-state timing, not a turbulent TGV validation.')
    assert status['steps'] <= 15 and args.steps <= 15 and status['rejected_steps'] == 0
    save(args.output/'smoke_summary.json', result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
