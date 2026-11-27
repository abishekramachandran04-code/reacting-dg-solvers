#!/usr/bin/env python3
"""Analyze diagnostic output without launching the solver."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def table(path):return np.atleast_1d(np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8'))
def scalar(value):return float(value) if np.isfinite(value) else None

def analyze(output):
    output=Path(output);manifest=json.loads((output/'manifest.json').read_text());summary={}
    quadrature=manifest.get('chemistry_quadrature','gll')
    points=manifest.get('chemistry_gauss_points',0)
    correction_description='Aswin clipping with quadrature-point polynomial repair' if manifest.get('correction')=='aswin' else 'original Aswin nodal correction'
    quadrature_description=f'Gauss chemistry in actual RK evolution ({str(points)+" points" if points else "point counts recorded per case in the manifest"})' if quadrature=='gauss' else 'original GLL chemistry in actual RK evolution'
    lines=['# Chemistry / premixed flame diagnosis','',
        'Five accepted steps per case: smoke checks only.' if manifest['mode']=='smoke' else 'Instrumented LSERK2 trajectories. These are diagnosis runs, not a new validation reference.','',
        f'All cases retain full mass, HLLC and {correction_description}, with {quadrature_description}. Flame retains BR2. Stage 10/11 files compare the original GLL source with Gauss on frozen states.','']
    for name,config in manifest['cases'].items():
        directory=output/config.get('directory',name);entry=dict(execution=config['status'],chemistry_quadrature=quadrature);summary[name]=entry
        if config['status']!='completed':entry['error']=config.get('error','incomplete');continue
        entry.update(json.loads((directory/'status.json').read_text()))
        states=table(directory/'states.csv');checks=table(directory/'checks.csv');clips=table(directory/'clipping.csv')
        initial=table(directory/'initial.csv');final=table(directory/'final.csv')
        entry['max_spatial_T_spread_K']=scalar(np.max(states['T_max']-states['T_min']))
        entry['max_nonconstant_U_relative']=scalar(np.max(states['nonconstant_U_relative']))
        deviated=states[(states['T_max']-states['T_min'])>1e-6]
        entry['first_logged_spatial_T_spread_over_1e_6_K']=None if not len(deviated) else {k:scalar(deviated[k][0]) for k in ['step','stage','time']}
        entry['max_sampled_clipping_pressure_change_Pa']=scalar(np.max(clips['max_abs_dp_Pa']))
        entry['invalid_raw_samples_max']=int(np.max(states['invalid']))
        entry['max_transport_split_relative_error']=scalar(np.max(checks['transport_split_relative_error']))
        entry['pressure_chain_rule_relative_error']=scalar(np.max(checks['pressure_chain_rule_relative_error']))
        entry['gauss_probe_failures']=int(np.count_nonzero(checks['gauss_probe_valid']==0))
        entry['initial_pressure_range_Pa']=[scalar(np.nanmin(initial['p'])),scalar(np.nanmax(initial['p']))]
        entry['final_pressure_range_Pa']=[scalar(np.nanmin(final['p'])),scalar(np.nanmax(final['p']))]
        entry['max_abs_pressure_change_at_fixed_samples_Pa']=scalar(np.nanmax(abs(final['p']-initial['p'])))
        entry['pressure_sampling_note']='signed raw-polynomial EOS at nodes and centers; invalid samples are counted'
        budget_path=directory/'budget_1_0.csv'
        if not budget_path.exists():budget_path=directory/'budget_1_0.csv.gz'
        budget=table(budget_path)
        entry['initial_pressure_rate_max_abs_Pa_s']={k.removeprefix('dp_'):scalar(np.nanmax(abs(budget[k]))) for k in budget.dtype.names if k.startswith('dp_')}
        if (directory/'mode_probe.csv').is_file():
            m=table(directory/'mode_probe.csv');entry['mode_probe']={k:scalar(m[k][0]) for k in m.dtype.names}
            u=table(directory/'uniform_check.csv');entry['uniform_check']={k:scalar(np.max(abs(u[k]))) for k in ['initial_state_max_error','chemistry_source_max_error','advection_residual_linf','diffusion_residual_linf']}
        balance=table(directory/'inventory_balance.csv');entry['inventory_balance_max_absolute_closure']=scalar(np.max(abs(balance['closure_error'])))
        with (directory/'correction_mass.csv').open() as stream:entry['integrated_species_correction']=list(csv.DictReader(stream))
        selected=states[(states['event']=='before_rhs')&(states['stage']==0)]
        selected=np.concatenate([selected,states[states['event']=='final']])
        selected=np.sort(selected,order='time')
        if config['case']=='ignition':
            ref=table(output/'references/ignition_reference.csv')
            r=np.interp(selected['time'],ref['time'],ref['T'])
            entry['T_envelope_error_vs_interpolated_reactor_K']=scalar(max(np.max(abs(selected['T_min']-r)),np.max(abs(selected['T_max']-r))))
            fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
            axes[0].plot(selected['time']*1e6,r,'k',label='Cantera sampled reference')
            axes[0].plot(selected['time']*1e6,selected['T_min'],label='DG min');axes[0].plot(selected['time']*1e6,selected['T_max'],'--',label='DG max')
            axes[0].set(ylabel='T [K]');axes[0].legend(fontsize=8)
            axes[1].plot(selected['time']*1e6,selected['T_max']-selected['T_min']);axes[1].set(ylabel='Spatial T spread [K]')
            axes[2].semilogy(selected['time']*1e6,np.maximum(selected['nonconstant_U_relative'],1e-30));axes[2].set(ylabel='Nonconstant conservative mode')
            for ax in axes:ax.set_xlabel('time [microseconds]');ax.grid(alpha=.2)
        else:
            fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
            centers=np.isclose(final['xi'],.5);nodes=np.isclose(final['xi'],0)|np.isclose(final['xi'],1)
            if config['degree']==0:nodes=centers
            for ax,mask,title in [(axes[0],centers,'Cell centers'),(axes[1],nodes,'Element endpoint nodes')]:
                ax.plot(initial['x'][mask]*1000,initial['p'][mask]-101325,label='initial')
                ax.plot(final['x'][mask]*1000,final['p'][mask]-101325,label='final');ax.set(title=title,xlabel='x [mm]',ylabel='p - 101325 [Pa]');ax.legend(fontsize=8)
            axes[2].plot(clips['time']*1e6,clips['max_abs_dp_Pa']);axes[2].set(xlabel='time [microseconds]',ylabel='Sampled clipping pressure change [Pa]')
            for ax in axes:ax.grid(alpha=.2)
        fig.suptitle(name);fig.savefig(directory/'diagnosis.png',dpi=150);plt.close(fig)
        if config['case']=='flame':
            b=budget[np.isclose(budget['xi'],.5)]
            fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
            for k in ['dp_advection','dp_stress','dp_heat','dp_species','dp_chemistry','dp_total']:
                ax.plot(b['x']*1000,b[k],label=k.removeprefix('dp_'))
            ax.set(xlabel='x [mm]',ylabel='Initial pressure rate [Pa/s]',xlim=(14,17),title=name)
            ax.grid(alpha=.2);ax.legend(fontsize=8);fig.savefig(directory/'initial_pressure_budget.png',dpi=150);plt.close(fig)
        lines+=[f'## {name}','',f"Steps {entry['steps']}; t={entry['time_s']:.9g} s; wall={entry['wall_s']:.3f} s.",
            f"Maximum spatial T spread: {entry['max_spatial_T_spread_K']} K. Maximum sampled clipping pressure change: {entry['max_sampled_clipping_pressure_change_Pa']} Pa.",
            f"Initial pressure-rate maxima [Pa/s]: {entry['initial_pressure_rate_max_abs_Pa_s']}",
            f"Gauss frozen-state probes rejected: {entry['gauss_probe_failures']}; inspect checks.csv for locations/reasons.",'']
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('DIAGNOSIS REPORT',output/'REPORT.md',flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();analyze(a.output)
