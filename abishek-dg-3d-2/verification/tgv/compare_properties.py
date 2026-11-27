#!/usr/bin/env python3
"""Measure constant versus Cantera properties on the same 8^3 TGV and stock FLEXI."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--end-star', type=float, default=20.)
    parser.add_argument('--ranks', type=int, default=4)
    parser.add_argument('--degree', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--flux', choices=('lf', 'hllc'), default='lf')
    parser.add_argument('--gradients',choices=('conservative_chain_rule','nodal_primitive'),default='conservative_chain_rule')
    args = parser.parse_args()
    if args.repeats < 1 or args.ranks < 1 or not np.isfinite(args.end_star) or args.end_star <= 0:
        parser.error('Repeat/rank counts and end time must be positive')
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Choose an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', DEAL_II_NUM_THREADS='1')
    results = []
    # Reverse the order on each repeat, to reduce systematic warmup/order bias.
    for repeat in range(args.repeats):
        order = ('constant', 'cantera') if repeat % 2 == 0 else ('cantera', 'constant')
        for model in order:
            folder = output / f'{model}_{repeat + 1}'
            print(f'Running {model}, repeat {repeat + 1}: 8^3 p={args.degree}, t*={args.end_star}', flush=True)
            with (output / f'{model}_{repeat + 1}.log').open('w') as log:
                subprocess.run([sys.executable, str(ROOT/'verification/tgv/compare_flexi.py'),
                    '--properties', model, '--degree', str(args.degree), '--flux', args.flux,
                    '--gradients',args.gradients,
                    '--end-star', str(args.end_star), '--ranks', str(args.ranks),
                    '--output', str(folder)], cwd=ROOT, env=env, stdout=log,
                    stderr=subprocess.STDOUT, check=True)
            result = json.loads((folder/'comparison.json').read_text())
            assert result['our_status']['completed'] and result['our_status']['rejected_steps'] == 0
            assert not result['flexi_dirty'], 'Stock FLEXI source has changed'
            with (folder/'ours/history.csv').open() as stream:
                history = list(csv.DictReader(stream))
            result['sampled_median_step_seconds'] = statistics.median(float(row['step_seconds']) for row in history[1:])
            result['mean_dt_star'] = args.end_star/result['our_status']['steps']
            result['folder'] = str(folder.relative_to(output))
            results.append(result)
            print(json.dumps(dict(model=model, repeat=repeat + 1,
                wall_seconds=result['our_wall_seconds'], steps=result['our_status']['steps'],
                sampled_median_step_seconds=result['sampled_median_step_seconds'])), flush=True)
    folders = [str(output/result['folder']/'ours') for result in results]
    with (output/'analysis.log').open('w') as log:
        subprocess.run([sys.executable, str(ROOT/'verification/tgv/analyze.py'), *folders],
                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    binary = hashlib.sha256((ROOT/'build/reactive_euler_3d').read_bytes()).hexdigest()
    assert all(result['binary_sha256'] == binary for result in results)
    medians = {}
    for model in ('cantera', 'constant'):
        group = [result for result in results if result['property_model'] == model]
        medians[model] = dict(
            wall_seconds=statistics.median(result['our_wall_seconds'] for result in group),
            sampled_step_seconds=statistics.median(result['sampled_median_step_seconds'] for result in group),
            steps=[result['our_status']['steps'] for result in group],
            max_K_difference_from_flexi=max(result['kinetic_energy']['max_abs_difference'] for result in group))
    constant_folder = output/next(result['folder'] for result in results if result['property_model']=='constant')
    cantera_folder = output/next(result['folder'] for result in results if result['property_model']=='cantera')
    def flow(folder):
        with (folder/'ours/tgv_history.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        return np.array([[float(row['time_star']), float(row['kinetic_energy_star'])] for row in rows])
    fixed, variable = flow(constant_folder), flow(cantera_folder)
    vk = np.interp(fixed[:, 0], variable[:, 0], variable[:, 1])
    np.savetxt(output/'property_energy_comparison.csv', np.c_[fixed, vk, fixed[:, 1]-vk],
               delimiter=',', header='time_star,constant_K_star,cantera_K_star,difference', comments='')
    report = dict(cells_per_axis=8, degree=args.degree, flux=args.flux, ranks=args.ranks,
        viscous_gradients=args.gradients,
        end_star=args.end_star, repeats=args.repeats, binary_sha256=binary, medians=medians,
        wall_speedup=medians['cantera']['wall_seconds']/medians['constant']['wall_seconds'],
        sampled_step_speedup=medians['cantera']['sampled_step_seconds']/medians['constant']['sampled_step_seconds'],
        flexi_median_wall_seconds=statistics.median(result['flexi_wall_seconds'] for result in results),
        constant_vs_cantera_max_K_difference=float(np.max(np.abs(fixed[:, 1]-vk))),
        constant_vs_cantera_max_K_difference_relative_initial=float(np.max(np.abs(fixed[:, 1]-vk))/fixed[0, 1]),
        constant_coefficients=next(result['our_configuration']['constant_properties'] for result in results if result['property_model']=='constant'),
        timing_note='Sequential runs; process wall times include MPI launch, startup and output. SSPRK3 and output cadence identical in our two models; FLEXI uses RK3-3 and five fields versus our six.',
        results=results)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        axes[0].plot(variable[:, 0], variable[:, 1], label='Our Cantera')
        axes[0].plot(fixed[:, 0], fixed[:, 1], '--', label='Our constant properties')
        flexi = np.loadtxt(constant_folder/'kinetic_energy_comparison.csv', delimiter=',', skiprows=1)
        axes[0].plot(flexi[:, 0], flexi[:, 2], ':', label='Stock FLEXI')
        axes[0].set(xlabel='Convective time', ylabel='Normalized kinetic energy', title=f'8³, p={args.degree}, {args.flux.upper()}')
        axes[0].legend(); axes[0].grid(alpha=.25)
        bars = axes[1].bar(['Our Cantera', 'Our constant', 'Stock FLEXI'],
            [medians['cantera']['wall_seconds'], medians['constant']['wall_seconds'], report['flexi_median_wall_seconds']])
        axes[1].bar_label(bars, fmt='%.2f s')
        axes[1].set(ylabel='Median process wall time [s]', title=f'Through t*={args.end_star:g}; {args.ranks} MPI ranks')
        axes[1].set_ylim(0, max(bar.get_height() for bar in bars)*1.15)
        fig.savefig(output/'comparison.png', dpi=170)
        plt.close(fig)
    except ImportError:
        pass
    (output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: value for key, value in report.items() if key!='results'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
