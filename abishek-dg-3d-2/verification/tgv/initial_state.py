"""Audit compressible TGV interpolation at t=0; never launches a time solver."""
import argparse
import copy
import csv
import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'verification/reference_suite'))
from common import environment, mpi_binding, read_case, save, sha, write_case


def audit(binary, template, output, n, p, points, ranks, binding):
    output.mkdir(parents=True, exist_ok=False)
    case = copy.deepcopy(template)
    case['Mesh'].update(cells=','.join([str(n)] * 3), degree=str(p))
    case['Numerics'].update({'fluid gauss points': str((3*p+3)//2),
                             'chemistry gauss points': str(p+1)})
    case['Output'].update(directory=str(output), snapshots='false', **{'csv snapshots': 'false'})
    parameter_file = output/'input.prm'
    write_case(parameter_file, case)
    command = ['mpirun', '--bind-to', binding]
    if binding == 'none':
        command.append('--oversubscribe')
    else:
        command += ['--map-by', binding]
        if binding == 'hwthread':
            command.append('--use-hwthread-cpus')
    command += ['-np', str(ranks), str(binary), str(parameter_file), str(points), str(output/'audit.json')]
    save(output/'launch.json', dict(command=command, binary_sha256=sha(binary),
                                   input_sha256=sha(parameter_file), solver_steps=0))
    with (output/'run.log').open('w') as log:
        subprocess.run(command, cwd=ROOT, env=environment(), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    result = json.loads((output/'audit.json').read_text())
    if result['time'] != 0 or result['steps'] != 0 or result['species_corrected_cells'] != 0:
        raise RuntimeError('Expected uncorrected, initial-only nonreacting field')
    result['folder'] = str(output)
    print(f"n={n:2} p={p} q={points:2}: K*={result['audit']['kinetic_energy_star']:.10g}, "
          f"Omega*={result['audit']['enstrophy_star']:.10g}, "
          f"eps_d*={result['audit']['dilatational_dissipation_star']:.5g}, "
          f"{result['wall_seconds']:.1f}s", flush=True)
    return result


def relative_errors(record):
    return {name: record['audit'][name]/record['analytic'][name]-1 for name in
            ('kinetic_energy_star', 'enstrophy_star', 'solenoidal_dissipation_star')}


def plot(records, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    panels = [('kinetic_energy_star', 'Kinetic energy error (%)', True),
              ('enstrophy_star', 'Enstrophy error (%)', True),
              ('solenoidal_dissipation_star', 'Solenoidal dissipation error (%)', True),
              ('divergence_l2_star', 'Divergence RMS (dimensionless)', False),
              ('dilatational_dissipation_star', 'Dilatational dissipation (dimensionless)', False),
              ('temperature_max_error_K', 'Maximum sampled temperature error (K)', False)]
    for axis, (name, label, relative) in zip(axes.flat, panels):
        for p in sorted({r['degree'] for r in records}):
            selected = sorted((r for r in records if r['degree'] == p), key=lambda r: r['cells_per_axis'])
            x = [r['cells_per_axis']*(p+1) for r in selected]
            y = [abs(relative_errors(r)[name])*100 if relative else r['audit'][name] for r in selected]
            axis.loglog(x, [max(v, 1e-16) for v in y], 'o-', label=f'p={p}')
        axis.set_title(label)
        axis.set_xlabel('Scalar DOFs per direction: n(p+1)')
        ticks = sorted({r['cells_per_axis']*(r['degree']+1) for r in records})
        axis.set_xticks(ticks, [str(x) for x in ticks], fontsize=9)
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.tick_params(axis='x', which='minor', bottom=False, labelbottom=False)
        axis.grid(True, which='both', alpha=.25)
    axes[0, 0].legend()
    fig.suptitle('Compressible TGV at t*=0: actual conservative nodal interpolation\n'
                 'Cantera, M=0.5, Re=1600; independent higher-quadrature diagnostics')
    fig.savefig(output/'initial_state_convergence.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cells', type=int, nargs='+', default=[8, 16, 32])
    parser.add_argument('--degrees', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--ranks', type=int, default=6)
    parser.add_argument('--bind-to', choices=['auto', 'core', 'none', 'hwthread'], default='auto')
    parser.add_argument('--binary', type=Path, default=ROOT/'build/reactive_3d_tgv_initial')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--skip-quadrature-check', action='store_true')
    args = parser.parse_args()
    if args.ranks < 1 or any(n < 1 for n in args.cells) or any(p not in (1, 2, 3) for p in args.degrees):
        parser.error('Require positive cells/ranks and p=1,2,3')
    output = args.output.resolve()
    if output.exists():
        parser.error('Use a new output directory to preserve existing results')
    output.mkdir(parents=True)
    binary = args.binary.resolve()
    source = ROOT/'cases/tgv/compressible_hllc_8_p1.prm'
    template = read_case(source)
    binding = mpi_binding(args.ranks, args.bind_to)
    records, checks = [], []
    for n in sorted(set(args.cells)):
        for p in sorted(set(args.degrees)):
            records.append(audit(binary, template, output/f'n{n}_p{p}', n, p, 2*p+4, args.ranks, binding))
    if not args.skip_quadrature_check:
        n = min(args.cells)
        for p in sorted({min(args.degrees), max(args.degrees)}):
            baseline = next(r for r in records if r['cells_per_axis'] == n and r['degree'] == p)
            extra = audit(binary, template, output/f'n{n}_p{p}_q{2*p+6}', n, p, 2*p+6, args.ranks, binding)
            delta = {key: abs(extra['audit'][key]-baseline['audit'][key]) for key in baseline['audit']
                     if key not in ('T_min', 'T_max', 'temperature_max_error_K')}
            # Temperature extrema vary with the sampling grid; integrated quantities should converge.
            tolerances = {key: max(1e-11, abs(baseline['audit'][key])*1e-6) for key in delta}
            if any(delta[key] > tolerances[key] for key in delta):
                raise RuntimeError(f'Audit quadrature has not converged: {delta}')
            checks.append(dict(cells_per_axis=n, degree=p, points=[2*p+4, 2*p+6],
                               absolute_differences=delta, passed=True))
    fields = ['cells_per_axis', 'degree', 'dofs_per_axis', 'kinetic_energy_error_percent',
              'enstrophy_error_percent', 'solenoidal_dissipation_error_percent',
              'dilatational_dissipation_star', 'divergence_l2_star', 'temperature_max_error_K',
              'velocity_relative_l2_error', 'density_relative_l2_error', 'wall_seconds']
    with (output/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in records:
            error = relative_errors(r)
            writer.writerow(dict(cells_per_axis=r['cells_per_axis'], degree=r['degree'],
                dofs_per_axis=r['cells_per_axis']*(r['degree']+1),
                kinetic_energy_error_percent=100*error['kinetic_energy_star'],
                enstrophy_error_percent=100*error['enstrophy_star'],
                solenoidal_dissipation_error_percent=100*error['solenoidal_dissipation_star'],
                **{key: r['audit'][key] for key in fields[6:11]}, wall_seconds=r['wall_seconds']))
    save(output/'summary.json', dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        purpose='Initial-state interpolation and diagnostics only; no time advancement or residual evaluation',
        template=str(source), template_sha256=sha(source), binary_sha256=sha(binary),
        total_solver_steps=0, cases=records, quadrature_checks=checks))
    plot(records, output)
    print(f'Report and plot: {output}', flush=True)


if __name__ == '__main__':
    main()
