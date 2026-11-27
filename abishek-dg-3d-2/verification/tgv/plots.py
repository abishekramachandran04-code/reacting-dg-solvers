"""Static TGV figures from saved histories; never launches a solver."""
import json
from pathlib import Path

import numpy as np


def load_record(folder, analyzed=None):
    from verification.tgv.analyze import analyze
    folder = Path(folder)
    data, rate, summary = analyzed if analyzed is not None else analyze(folder)
    setup = json.loads((folder/'tgv_setup.json').read_text())
    config = json.loads((folder/'configuration.json').read_text())
    status = json.loads((folder/'status.json').read_text())
    from common import rows, save
    raw = rows(folder/'history.csv')
    history = {key: np.array([row[key] for row in raw]) for key in raw[0]}
    tg = setup['actual_parameters']['Taylor Green']
    rho, velocity, length = (float(tg[key]) for key in
                            ('reference density', 'velocity scale', 'length scale'))
    plan = dict(setup, property_model=config['property_model'],
                viscous_gradients=config['viscous_gradients'], integrator=config['integrator'],
                correction=config.get('correction','aswin'))
    summary.update(cells_per_axis=setup['cells_per_axis'], degree=config['degree'],
        rejected_steps=status['rejected_steps'], wall_seconds=status['wall_seconds'],
        enstrophy_star_peak=float(data['enstrophy_star'].max()),
        enstrophy_peak_time_star=float(data['time_star'][np.argmax(data['enstrophy_star'])]))
    save(folder/'tgv_analysis.json', summary)
    from verification.tgv.reference_plots import load_reference
    return dict(folder=folder, plan=plan, data=data, rate=rate, history=history,
                dissipation_scale=rho*velocity**3/length, velocity_scale=velocity, summary=summary,
                reference=load_reference(plan))


def plot_records(records, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    if not records:
        raise ValueError('No completed TGV histories to plot')
    from verification.tgv.reference_plots import load_reference
    for record in records:
        if 'reference' not in record:
            record['reference']=load_reference(record['plan'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    colors = {n: f'C{i}' for i, n in enumerate(sorted({r['plan']['cells_per_axis'] for r in records}))}
    styles = {1: '-', 2: '--', 3: ':'}
    distinct_colors = len({(r['plan']['cells_per_axis'],r['plan']['degree']) for r in records}) < len(records)
    material = ', '.join(sorted({{'constant':'Constant properties', 'cantera':'Cantera'}.get(
        r['plan'].get('property_model','cantera'), r['plan'].get('property_model','cantera')) for r in records}))
    gradients = ', '.join(sorted({{'conservative_chain_rule':'Conservative gradients',
        'nodal_primitive':'Nodal primitive gradients'}.get(r['plan']['viscous_gradients'],
        r['plan']['viscous_gradients']) for r in records}))
    families = ', '.join(sorted({r['plan'].get('family','low_mach').replace('_',' ') for r in records}))
    fluxes = '/'.join(sorted({r['plan']['flux'].upper() for r in records}))
    title = f'TGV | {families} | {material}\n{gradients} | SSPRK3 | {fluxes}'

    def label(r):
        p = r['plan']
        suffix=f", {p.get('correction','aswin')}" if any(x['plan'].get('correction','aswin')!='aswin' for x in records) else ''
        return f"{p['cells_per_axis']}³ elements, p={p['degree']}, {p['flux'].upper()}"+suffix

    from verification.tgv.reference_plots import add_reference, comparison_plots

    def figure(filename, titles, shape, values, lifted_axis=None, reference_keys=None):
        fig, axes = plt.subplots(*shape, figsize=(5*shape[1], 3.5*shape[0]),
                                 constrained_layout=True, squeeze=False)
        for index, r in enumerate(records):
            n, p = r['plan']['cells_per_axis'], r['plan']['degree']
            color=f'C{index}' if distinct_colors else colors[n]
            for panel, (ax, (x, y)) in enumerate(zip(axes.flat, values(r))):
                finite = np.isfinite(x) & np.isfinite(y)
                overlay=panel==lifted_axis and 'enstrophy_lifted_star' in r['data']
                ax.plot(x[finite], y[finite], color=color,
                        linestyle='--' if overlay else styles.get(p,'-') if len(records)>1 else '-',
                        label=label(r)+(' raw' if overlay else ''))
                if overlay:
                    ax.plot(r['data']['time_star'], r['data']['enstrophy_lifted_star'], color=color,
                            linestyle='-', label=label(r)+' lifting-corrected')
        for ax, subtitle in zip(axes.flat, titles):
            ax.set(title=subtitle, xlabel=r'Convective time $t^*=tU_0/L_0$')
            ax.title.set_fontsize(11)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(alpha=.25)
        reference_added=False
        for panel,key in enumerate(reference_keys or []):
            if key and add_reference(axes.flat[panel],key,records):
                axes.flat[panel].legend(fontsize=6.5)
                reference_added=True
        for ax in list(axes.flat)[len(titles):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=8, ncol=2 if len(records)>4 else 1)
        if lifted_axis is not None:
            axes.flat[lifted_axis].legend(fontsize=7)
        fig.suptitle(title+('\nReference model differences: see reference_comparison.json' if reference_added else ''), fontsize=11)
        fig.savefig(output/filename, dpi=180)
        plt.close(fig)

    def flow(r, key):
        return r['data']['time_star'], r['data'][key]

    figure('kinetic_energy.png', [r'Kinetic energy $K^*$'], (1,1),
           lambda r: [flow(r,'kinetic_energy_star')], reference_keys=['kinetic_energy_star'])
    figure('enstrophy.png', [r'Enstrophy $\Omega^*$: raw / lifting-corrected'], (1,1),
           lambda r: [flow(r,'enstrophy_star')], lifted_axis=0, reference_keys=['enstrophy_star'])
    figure('overview.png', [r'Kinetic energy $K^*$', r'Resolved enstrophy $\Omega^*$',
           r'Kinetic-energy decay $-dK^*/dt^*$', 'Maximum temperature [K]'], (2,2),
           lambda r: [flow(r,'kinetic_energy_star'), flow(r,'enstrophy_star'),
                      (r['data']['time_star'],r['rate']), flow(r,'T_max')], lifted_axis=1,
           reference_keys=['kinetic_energy_star','enstrophy_star','kinetic_decay_star','T_max'])
    if any('enstrophy_lifted_star' in r['data'] for r in records):
        def available(r,key):
            t=r['data']['time_star']
            return t,r['data'].get(key,np.full_like(t,np.nan))
        figure('enstrophy_lifting.png', ['Raw enstrophy*', 'Lifting-corrected enstrophy*',
                'Squared-lifting contribution*', 'Signed cross contribution*'], (2,2),
               lambda r: [available(r,k) for k in ('enstrophy_star','enstrophy_lifted_star',
                          'enstrophy_lifting_self_star','enstrophy_lifting_cross_star')])
        figure('enstrophy_density_weighted.png', ['Density-weighted raw enstrophy*',
                'Density-weighted lifted enstrophy*'], (1,2),
               lambda r: [available(r,k) for k in ('enstrophy_density_weighted_star',
                          'enstrophy_lifted_density_weighted_star')])
        figure('dissipation_lifted.png', ['Reconstructed strain dissipation*',
                'Reconstructed pressure work*', 'Reconstructed solenoidal proxy*',
                'Reconstructed dilatational proxy*'], (2,2),
               lambda r: [available(r,k) for k in ('viscous_dissipation_lifted_star',
                          'pressure_dilatation_lifted_star','solenoidal_dissipation_lifted_star',
                          'dilatational_dissipation_lifted_star')],
               reference_keys=[None,None,'solenoidal_dissipation_star','dilatational_dissipation_star'])
    figure('dissipation.png', ['Kinetic-energy decay: -dK*/dt*', 'Volume viscous dissipation*',
        'Solenoidal dissipation proxy*', 'Dilatational dissipation proxy*',
        'Pressure dilatation* (volume)', 'Volume budget remainder*; interfaces omitted'], (2,3),
        lambda r: [(r['data']['time_star'],r['rate']), flow(r,'viscous_dissipation_star'),
            (r['data']['time_star'],r['data']['solenoidal_dissipation']/r['dissipation_scale']),
            (r['data']['time_star'],r['data']['dilatational_dissipation']/r['dissipation_scale']),
            flow(r,'pressure_dilatation_star'),
            (r['data']['time_star'],r['data']['pressure_dilatation_star']
             -r['data']['viscous_dissipation_star']+r['rate'])],
        reference_keys=['kinetic_decay_star',None,'solenoidal_dissipation_star','dilatational_dissipation_star'])
    figure('thermodynamics.png', ['Minimum temperature [K]', 'Maximum temperature [K]',
        'Maximum Mach number', 'Minimum density [kg/m³]', 'Mean heat release [W/m³]'], (2,3),
        lambda r: [flow(r,k) for k in ('T_min','T_max','max_mach','rho_min','mean_heat_release')],
        reference_keys=[None,'T_max'])

    def steps(r):
        h = r['history']
        t, tau = h['time_star'][1:], r['plan']['final_time_s']/r['plan']['end_time_star']
        return [(t,h[k][1:]/tau) for k in ('dt','dt_advection','dt_diffusion')] + [
            (t,h['step_seconds'][1:]), (t,h['wall_seconds'][1:]), (t,h['rejected'][1:])]

    figure('timestepping.png', ['Accepted timestep, dt*', 'Advection limit, dt*',
        'Diffusion limit, dt*', 'Sampled step wall time [s]', 'Elapsed wall time [s]',
        'Cumulative rejected steps'], (2,3), steps)

    def conservation(r):
        h, t = r['history'], r['history']['time_star']
        def relative(k):
            return (h[k]-h[k][0])/max(abs(h[k][0]),1e-30)
        momentum = np.max(np.abs(np.array([h[k]-h[k][0] for k in
            ('integral_rhou','integral_rhov','integral_rhow')])),axis=0)
        species = [np.abs(relative(k)) for k in h if k.startswith('integral_rhoY_')]
        return [(t,relative('integral_rho')), (t,relative('integral_rhoE')),
                (t,momentum/(abs(h['integral_rho'][0])*r['velocity_scale'])),
                (t,np.max(species,axis=0) if species else np.zeros_like(t))]

    figure('conservation.png', ['Relative mass change', 'Relative total-energy change',
        'Maximum momentum drift / (mass0 U0)', 'Maximum independent-species relative drift'],
        (2,2), conservation)
    comparison_plots(records,output)
    (output/'README.md').write_text(
        '# TGV diagnostic plots\n\n'
        'Generated from completed saved histories. No solver rerun is required.\n\n'
        'Volume-gradient dissipation and pressure work exclude interface/BR2 lifting '
        'contributions. Appended lifted diagnostics use a central velocity trace and exact full-mass '
        'face lifting. The full discrete energy budget is distinct from either gradient diagnostic. '
        'The raw-plus-squared-lifting-plus-cross identity is checked during analysis.\n\n'
        'reference_comparison.png shows the complete published curves and the simulated window. '
        'reference_comparison.json records sources, hashes, normalization, model differences and time overlap. '
        'Only supported observables are overlaid; no reference curve is extrapolated. '
        'Digitized literature curves are approximate and are not matched-case error targets.\n')


def postprocess_completed(folder, output, completed_folders):
    """Single hook shared by the launcher and read-only workflow checks."""
    records = [load_record(f) for f in completed_folders]
    plot_records([records[-1]], Path(folder)/'plots')
    if len(records)==1:
        import shutil
        shutil.copytree(Path(folder)/'plots',Path(output)/'plots',dirs_exist_ok=True)
    else:
        plot_records(records, Path(output)/'plots')
    return [str(p) for p in sorted((Path(folder)/'plots').glob('*.png'))]
