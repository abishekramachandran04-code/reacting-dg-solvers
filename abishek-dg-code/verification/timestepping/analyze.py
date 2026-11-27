#!/usr/bin/env python3
"""Full-polynomial comparisons and separate timing measurements; PNG only."""
from pathlib import Path
import html
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reference_suite'))
sys.path.insert(0,str(HERE.parent/'diagnostics'))
from common import read,save
from full_field import Field,Thermodynamics

def table(path):
    return np.atleast_1d(np.genfromtxt(path,delimiter=',',names=True,encoding='utf8'))

def analyze(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);manifest=read(output/'manifest.json');refs=output/'references'
    thermo=Thermodynamics(refs/'LiDryer.yaml');plots=output/'plots';plots.mkdir(exist_ok=True)
    ignition=table(refs/'ignition_reference.csv') if (refs/'ignition_reference.csv').exists() else None
    pelec=np.load(refs/'pelec_profiles.npz') if (refs/'pelec_profiles.npz').exists() else None
    report=['# Time integration comparison','',
        'Full DG reconstructions, 129 points per cell including both traces. Each plot contains two datasets.',
        'All schemes keep GLL fluid integration, p+1 Gauss chemistry, full mass and nodal projection.',
        'Strang schemes are second order overall. BDF chemistry uses the existing Cantera conservative source.',
        'The PeleC reference includes bulk viscosity and fitted transport; this solver retains its current transport.',
        'Five-step smokes establish executability, not benchmark accuracy. Full runs require timestep refinement.',
        'Counters labelled rank0 count work on rank 0. Timing maxima of different components need not add to total wall time.','',
        '| Run | Steps | End [us] | Wall [s] | Integration [s] | Macro dt estimates [s] | Split source estimates [s] | Final T error [K] | Final p error [Pa] |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    results={};images=[]
    for name,entry in manifest['runs'].items():
        directory=output/entry['directory']
        if entry['status']!='completed' or not (directory/'final.csv').exists():
            report.append(f'| {name} | failed/incomplete | | | | | | | |');continue
        try:
            status=read(directory/'status.json');history=table(directory/'history.csv')
            initial=Field(directory/'initial.csv',entry['degree'],thermo).at(np.linspace(0,1,129))
            field=Field(directory/'final.csv',entry['degree'],thermo)
            values=field.at(np.linspace(0,1,129));case=entry['case']
            metrics=dict(status=status,polynomial_fit_error=field.fit_error,
                final_temperature_spread_K=float(np.ptp(values['T'])),final_max_velocity_m_s=float(np.max(abs(values['u']))),
                final_mass_change=float(history['mass_change'][-1]),final_energy_change=float(history['energy_change'][-1]),
                reference_comparison_available=False)
            reference={}
            if case=='ignition':
                reference={key:np.full(values['x'].shape,np.interp(status['time_s'],ignition['time'],ignition[key]))
                    for key in ['T','p']+['Y_'+s for s in thermo.names]}
                reference['u']=np.zeros_like(values['u'])
                metrics['reference_comparison_available']=True
                metrics['history_temperature_max_error_K']=float(np.max(abs(.5*(history['T_min']+history['T_max'])-
                    np.interp(history['time'],ignition['time'],ignition['T']))))
                for key,scale,unit in [('T',1.,'Temperature [K]'),('p',1e-5,'Pressure [bar]')]:
                    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
                    # min/max band is avoided: exactly one DG history curve.
                    ax.plot(ignition['time']*1e6,ignition[key]*scale,'k--',label='Cantera CV reference')
                    ax.plot(history['time']*1e6,.5*(history[key+'_min']+history[key+'_max'])*scale,
                        label=f"{entry['scheme']} p={entry['degree']}")
                    ax.set(xlabel='Time [microseconds]',ylabel=unit,xlim=(0,max(status['time_s']*1e6,1e-9)))
                    ax.grid(alpha=.25);ax.legend();assert len(ax.lines)==2
                    file=f'{name}_{key}_history.png';fig.savefig(plots/file,dpi=140);plt.close(fig);images.append(file)
            elif pelec is not None and abs(status['time_s']-1e-5)<1e-14:
                reference={key:np.interp(values['x'],pelec['final_x'],pelec['final_'+key])
                    for key in ['T','p','u']+['Y_'+s for s in thermo.names]}
                metrics['reference_comparison_available']=True
            if reference:
                metrics['reference_max_abs_errors']={key:float(np.max(abs(values[key]-r))) for key,r in reference.items()}
            if case=='flame':
                # For short intervals there is no time-matched PeleC snapshot:
                # plot the DG initial and final profiles and label them clearly.
                matched=bool(reference)
                for key in ['p','u','T','Y_OH']:
                    for region,bounds in [('full',None),('flame',(14.,17.))]:
                        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
                        offset=101325 if key=='p' else 0
                        if matched:
                            ax.plot(pelec['final_x']*1000,pelec['final_'+key]-offset,'k--',label='PeleC at 10 microseconds')
                        else:
                            x0=np.column_stack([initial['x']*1000,np.full(len(initial['x']),np.nan)]).ravel()
                            y0=np.column_stack([initial[key]-offset,np.full(len(initial[key]),np.nan)]).ravel()
                            ax.plot(x0,y0,'k--',label='DG initial; no time-matched PeleC snapshot')
                        x=np.column_stack([values['x']*1000,np.full(len(values['x']),np.nan)]).ravel()
                        y=np.column_stack([values[key]-offset,np.full(len(values[key]),np.nan)]).ravel()
                        ax.plot(x,y,label=f"{entry['scheme']} p={entry['degree']} t={status['time_s']*1e6:.4g} us")
                        ax.set(xlabel='x [mm]',ylabel={'p':'p - 101325 [Pa]','u':'Velocity [m/s]',
                            'T':'Temperature [K]','Y_OH':'OH mass fraction'}[key],title=name)
                        if bounds:ax.set_xlim(*bounds)
                        ax.grid(alpha=.25);ax.legend();assert len(ax.lines)==2
                        file=f'{name}_{key}_{region}.png';fig.savefig(plots/file,dpi=140);plt.close(fig);images.append(file)
            np.savez_compressed(directory/'full_final_profile.npz',**values)
            results[name]=metrics
            error=metrics.get('reference_max_abs_errors',{})
            report.append(f"| {name} | {status['steps']} | {status['time_s']*1e6:.6g} | {status['wall_s']:.6g} | "
                f"{status['integration_wall_s']:.6g} | {status['dt_estimation_wall_s']:.6g} | {status['source_estimation_wall_s']:.6g} | "
                f"{error.get('T','n/a')} | {error.get('p','n/a')} |")
        except Exception as error:
            results[name]={'analysis_error':str(error)};report.append(f'| {name} | analysis failed: {error} | | | | | | | |')
    save(output/'metrics.json',results)
    (output/'REPORT.md').write_text('\n'.join(report)+'\n')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Time integrators</title>'
        '<h1>Time integration comparisons</h1><p><a href="REPORT.md">Measurements and limits</a></p>'+
        ''.join(f'<h2>{html.escape(name)}</h2><img style="max-width:100%" loading="lazy" src="plots/{name}">' for name in images))
    print('ANALYSIS',output/'REPORT.md',flush=True)

if __name__=='__main__':analyze(sys.argv[1])
