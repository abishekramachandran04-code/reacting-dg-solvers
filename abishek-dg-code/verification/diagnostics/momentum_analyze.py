#!/usr/bin/env python3
"""Read the accumulated RK momentum budget; never launch a solver."""
import json
from pathlib import Path
import numpy as np

def table(path):
    with path.open() as stream:names=stream.readline().strip().split(',')
    return np.atleast_1d(np.loadtxt(path,delimiter=',',skiprows=1,
        dtype=[(name,'U32' if name=='point' else 'f8') for name in names]))

def analyze(output):
    output=Path(output);manifest=json.loads((output/'manifest.json').read_text())
    summary={};report=['# Nodal premixed-flame momentum diagnosis','',
        'Every actual LSERK2 stage is accumulated, including stages between output snapshots.',
        'Convection and pressure use central face averages with the existing DG basis, quadrature and exact mass. Interface remainder = actual HLLC/LF advection minus those two operators. This split is diagnostic and does not replace the numerical flux.',
        'Velocity columns are an exact finite-change decomposition using the final density, not separately integrated acceleration equations.',
        'The existing physics, Gauss chemistry, correction, boundaries and adaptive timestep limits are retained.','']
    ref=np.load(output/'references/pelec_profiles.npz')
    rows=[]
    for name,config in manifest['cases'].items():
        directory=output/config.get('directory',name)
        entry={'execution':config['status']};summary[name]=entry
        if config['status']!='completed':entry['error']=config.get('error','incomplete');continue
        status=json.loads((directory/'status.json').read_text());entry.update(status)
        checks=table(directory/'momentum_checks.csv');probes=table(directory/'momentum_probes.csv')
        split_check=table(directory/'operator_split_check.csv')
        entry['operator_split_check_passed']=bool(np.all(split_check['passed']==1))
        if not entry['operator_split_check_passed']:raise RuntimeError(f'Central force operator check failed: {name}')
        entry['maximum_closure']={key:float(np.max(abs(checks[key]))) for key in ['rho_closure_max','m_closure_max','split_m_closure_max','du_closure_max']}
        entry['max_invalid_probes']=int(checks['invalid_probes'].max())
        entry['reference_comparison_at_10_microseconds']=abs(status['time_s']-1e-5)<1e-15
        entry['final_probes']={}
        for point in np.unique(probes['point']):
            a=probes[probes['point']==point][-1]
            values={key:(str(a[key]) if key=='point' else float(a[key])) for key in probes.dtype.names}
            if entry['reference_comparison_at_10_microseconds']:
                values['PeleC_u']=float(np.interp(a['x'],ref['final_x'],ref['final_u']))
                values['PeleC_p']=float(np.interp(a['x'],ref['final_x'],ref['final_p']))
                values['PeleC_m']=float(np.interp(a['x'],ref['final_x'],ref['final_rho']*ref['final_u']))
            entry['final_probes'][point]=values
            rows.append([config['degree'],a['x']*1000,a['u'],values.get('PeleC_u',np.nan),a['m'],
                         a['du_convective'],a['du_pressure'],a['du_interface'],a['du_viscous'],
                         a['du_chemistry'],a['du_correction'],a['du_density'],a['du_closure']])
        if max(entry['maximum_closure'].values())>1e-8:raise RuntimeError(f'Momentum bookkeeping failed: {name}')
        report.extend([f'## {name}','',f"Steps: {status['steps']}; final time: {status['time_s']:.12g} s; wall: {status['wall_s']:.3f} s.",
            f"Maximum absolute closure errors: {entry['maximum_closure']}",
            f"Invalid recorded probes: {entry['max_invalid_probes']}",''])
    np.savetxt(output/'momentum_probe_summary.csv',np.asarray(rows).reshape((-1,13)),delimiter=',',comments='',fmt='%.17g',
        header='degree,x_mm,u,PeleC_u,m,du_convective,du_pressure,du_interface,du_viscous,du_chemistry,du_correction,du_density,du_closure')
    (output/'momentum_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (output/'MOMENTUM_REPORT.md').write_text('\n'.join(report)+'\n')
    print('MOMENTUM REPORT',output/'MOMENTUM_REPORT.md',flush=True)
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();analyze(a.output)
