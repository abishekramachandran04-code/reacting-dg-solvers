#!/usr/bin/env python3
"""User-run p=1,2,3 correction matrix: two meshes for ignition and flame."""
import argparse
from datetime import datetime
import html
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run as diagnosis_run
from common import ROOT,read,save,sha


def table(path):
    return np.atleast_1d(np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8'))


def metrics(directory,case):
    result=dict(status=read(directory/'status.json'),quadrature=read(directory/'quadrature.json'))
    initial=table(directory/'initial.csv');final=table(directory/'final.csv')
    projected=table(directory/'projected.csv');states=table(directory/'states.csv')
    clips=table(directory/'clipping.csv');balance=table(directory/'inventory_balance.csv')
    corrected=states[np.isin(states['event'],['after_correction','final'])]
    result['max_invalid_corrected_probes']=int(corrected['invalid'].max())
    result['min_corrected_mass_fraction']=float(corrected['raw_Y_min'].min())
    result['final_invalid_dense_samples']=int(np.count_nonzero(final['invalid']))
    result['max_sampled_correction_pressure_change_Pa']=float(clips['max_abs_dp_Pa'].max())
    result['max_inventory_closure']=float(np.max(abs(balance['closure_error'])))
    result['max_scaled_inventory_closure']=float(np.max(abs(balance['closure_error'])/
        np.maximum(1.,abs(balance['initial']))))
    result['max_correction_inventory']=float(np.max(abs(balance['correction_change'])))
    result['projected_pressure_max_abs_Pa']=float(np.max(abs(projected['p']-101325)))
    for label,state in [('initial',initial),('final',final)]:
        mask=(state['x']>=.014)&(state['x']<=.017) if case=='flame' else np.ones(len(state),dtype=bool)
        result[label+'_pressure_range_Pa']=[float(state['p'][mask].min()-101325),float(state['p'][mask].max()-101325)]
    if case=='ignition':
        result['maximum_spatial_temperature_spread_K']=float(np.max(corrected['T_max']-corrected['T_min']))
        result['final_spatial_temperature_spread_K']=float(np.ptp(final['T']))
    else:
        reference=np.load(directory.parent/'references/pelec_profiles.npz')
        result['reference_error_sampling']='All saved within-cell samples, including both traces; not only cell centres.'
        for region,mask in [('domain',np.ones(len(final),dtype=bool)),
                            ('flame',(final['x']>=.014)&(final['x']<=.017))]:
            state=final[mask]
            result[region+'_reference_max_abs_errors']={key:float(np.max(abs(state[key]-
                np.interp(state['x'],reference['final_x'],reference['final_'+key]))))
                for key in ['p','u','T','Y_H2','Y_O2','Y_H2O','Y_OH']}
    return result


def ignition_pairs(directory,output,stem):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    state=table(directory/'states.csv')
    history=state[((state['event']=='before_rhs')&(state['stage']==0))|(state['event']=='final')]
    history=np.sort(history,order='time')
    ref=table(directory.parent/'references/ignition_reference.csv')
    files=[]
    for key,unit,scale in [('T','Temperature [K]',1.),('p','Pressure [bar]',1.e-5)]:
        fig,ax=plt.subplots(figsize=(9,5.5),layout='constrained')
        ax.plot(history['time']*1e6,np.interp(history['time'],ref['time'],ref[key])*scale,'k--',label='Cantera reference')
        ax.plot(history['time']*1e6,.5*(history[key+'_min']+history[key+'_max'])*scale,
                label='DG: midpoint of spatial min/max')
        assert len(ax.lines)==2
        ax.set(xlabel='Time [microseconds]',ylabel=unit,title=stem.replace('_',' '))
        ax.grid(alpha=.25);ax.legend()
        file=stem+'_'+key+'.png';fig.savefig(output/file,dpi=160);plt.close(fig);files.append(file)
    return files


def analyze(output):
    output=Path(output);manifest=read(output/'matrix.json');summary={}
    lines=['# Updated correction: degree and mesh comparison','',
        'Nodal projection; HLLC/LF fallback; BR2 for the flame; full mass; LSERK2;',
        'adaptive minimum timestep with CFL 0.15 and diffusion/chemistry safety 0.5.',
        'Fluid volume integration is GLL with p+1 points; chemistry is Gauss with p+1 points.',
        'Correction is Aswin nodal clipping plus species-only polynomial repair at evaluation points.',
        'Ignition is spatially uniform, so its 4/8-cell comparison tests uniform-state preservation,',
        'not resolution of a spatial flame. Its full interval is 200 microseconds; flame is 10 microseconds.',
        'PeleC retains its bulk-viscosity and fitted-transport differences. No automatic accuracy pass is asserted.','',
        'Flame error metrics include every saved within-cell sample and both traces. For denser reconstruction and exact polynomial species minima, use analyze_full_matrix.py.','',
        '| Case | Cells | p | Status | Steps | Wall [s] | Temperature comparison [K] |',
        '|---|---:|---:|---|---:|---:|---:|']
    pages=[];plots=output/'plots';plots.mkdir(exist_ok=True)
    for campaign,config in manifest['campaigns'].items():
        child=output/campaign
        if not (child/'manifest.json').is_file():continue
        inner=read(child/'manifest.json')
        if config['case']=='flame' and manifest['mode']=='full':
            completed=[str(v['degree']) for v in inner['cases'].values() if v['status']=='completed']
            plot_metadata=read(child/'nodal_pairs/plots.json') if (child/'nodal_pairs/plots.json').is_file() else {}
            if completed and (plot_metadata.get('sampling')!='full' or any(not (child/'nodal_pairs'/f'pressure_zoom_p{p}_nodal.png').is_file() for p in completed)):
                from plot_flame_pairs import main as plot_pairs
                plot_pairs([str(child),'--degrees',','.join(completed)])
        for name,run in inner['cases'].items():
            key=campaign+'/'+name;entry=dict(case=config['case'],cells=config['cells'],degree=run['degree'],execution=run['status'])
            summary[key]=entry
            directory=child/run.get('directory',name)
            if run['status']!='completed':
                entry['error']=run.get('error','incomplete')
                lines.append(f"| {config['case']} | {config['cells']} | {run['degree']} | {run['status']} | — | — | — |")
                continue
            entry.update(metrics(directory,config['case']))
            if entry['quadrature']['chemistry_points']!=run['degree']+1:
                raise RuntimeError('Unexpected chemistry point count: '+key)
            if manifest['mode']=='smoke' and entry['status']['steps']!=5:
                raise RuntimeError('Smoke did not take exactly five steps: '+key)
            if config['case']=='ignition':
                details=read(child/'summary.json')[name]
                entry['reactor_history_envelope_error_K']=details['T_envelope_error_vs_interpolated_reactor_K']
                entry['gauss_source_mode_gain']=details['mode_probe']['gauss_gain']
                error=entry['reactor_history_envelope_error_K']
                if manifest['mode']=='full':
                    files=ignition_pairs(directory,plots,f"ignition_N{config['cells']}_p{run['degree']}")
                    pages.extend([(key,'plots/'+file) for file in files])
            else:
                error=entry['flame_reference_max_abs_errors']['T'] if manifest['mode']=='full' else None
                if manifest['mode']=='smoke':
                    # Smoke profiles are not compared to a 10-us reference.
                    entry.pop('domain_reference_max_abs_errors',None)
                    entry.pop('flame_reference_max_abs_errors',None)
                if manifest['mode']=='full':
                    for field in ['pressure','velocity']:
                        for region in ['full','zoom']:
                            file=f'{campaign}/nodal_pairs/{field}_{region}_p{run["degree"]}_nodal.png'
                            if (output/file).exists():pages.append((key,file))
            value='—' if error is None else f'{error:.6g}'
            lines.append(f"| {config['case']} | {config['cells']} | {run['degree']} | completed | {entry['status']['steps']} | {entry['status']['wall_s']:.3f} | {value} |")
    if manifest['mode']=='smoke':lines+=['','Smoke mode: exactly five steps per case. No full-interval accuracy claim.']
    save(output/'matrix_summary.json',summary)
    (output/'MATRIX_REPORT.md').write_text('\n'.join(lines)+'\n')
    page=['<!doctype html><meta charset="utf-8"><title>Correction refinement matrix</title>',
          '<style>body{font-family:system-ui;max-width:1100px;margin:24px auto}img{width:100%;height:auto}</style>',
          '<h1>Correction: two meshes and p=1,2,3</h1><p>Each comparison image has two curves. No PDF.</p>',
          '<p><a href="MATRIX_REPORT.md">Report</a> | <a href="matrix_summary.json">All metrics</a></p>']
    for title,file in pages:
        page.append(f'<figure><figcaption>{html.escape(title)}: {html.escape(Path(file).name)}</figcaption><a href="{file}"><img loading="lazy" src="{file}"></a></figure>')
    (output/'index.html').write_text('\n'.join(page))
    print('MATRIX REPORT',output/'MATRIX_REPORT.md',flush=True)
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['full','smoke'],default='full')
    p.add_argument('--ranks',type=int,default=4)
    p.add_argument('--ignition-meshes',default='4,8')
    p.add_argument('--flame-meshes',default='256,512')
    p.add_argument('--build',type=Path,default=ROOT/'build-cantera')
    p.add_argument('--output',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--analyze-only',action='store_true')
    args=p.parse_args(argv)
    if args.analyze_only:
        if not args.output:p.error('--analyze-only needs --output')
        analyze(args.output.resolve());return 0
    meshes={name:[int(n) for n in text.split(',')] for name,text in [('ignition',args.ignition_meshes),('flame',args.flame_meshes)]}
    if args.ranks<1 or any(len(v)!=2 or len(set(v))!=2 or min(v)<max(2,args.ranks) for v in meshes.values()):
        p.error('Supply two distinct meshes per case, with at least one cell per MPI rank')
    binary=(args.build/'reactive_balance_diagnostics').resolve()
    if not binary.is_file():p.error('Build reactive_balance_diagnostics first')
    output=(args.output or ROOT/'verification/results'/f'correction_matrix_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    if output.exists() and not args.resume:p.error('Output exists; select a new path or --resume')
    settings=dict(mode=args.mode,ranks=args.ranks,meshes=meshes,degrees=[1,2,3],projection='nodal',
                  correction='aswin',chemistry_quadrature='gauss',chemistry_points='p+1',
                  fluid_quadrature='current',binary_sha256=sha(binary))
    output.mkdir(parents=True,exist_ok=True);path=output/'matrix.json'
    manifest=read(path) if path.exists() else dict(settings, campaigns={})
    if any(manifest[k]!=v for k,v in settings.items()):p.error('Resume requires the same settings and executable')
    failures=[]
    for case,counts in meshes.items():
        for count in counts:
            key=f'{case}_N{count}';child=output/key
            manifest['campaigns'][key]=dict(case=case,cells=count,status='running');save(path,manifest)
            command=['--case',case,'--mode',args.mode,'--ranks',str(args.ranks),'--degrees','1,2,3',
                '--projections','nodal','--ignition-cells',str(count if case=='ignition' else 8),
                '--flame-cells',str(count if case=='flame' else 256),'--ignition-dt','0','--flame-dt','0',
                '--ignition-time','2e-4','--flame-time','1e-5','--chemistry-quadrature','gauss',
                '--chemistry-gauss-points','0','--correction','aswin','--fluid-quadrature','current',
                '--diagnostic-every-ignition','100','--diagnostic-every-flame','100',
                '--build',str(args.build),'--output',str(child)]
            if case=='flame':command.append('--momentum-diagnostics')
            if args.resume and child.exists():command.append('--resume')
            try:
                if diagnosis_run.main(command):raise RuntimeError('One or more degree runs failed')
                manifest['campaigns'][key]['status']='completed'
            except Exception as error:
                failures.append(key);manifest['campaigns'][key].update(status='failed',error=str(error))
                print('CAMPAIGN FAILED',key,str(error),flush=True)
            save(path,manifest)
    analyze(output)
    print('MATRIX RESULTS',output,flush=True)
    return int(bool(failures))


if __name__=='__main__':sys.exit(main())
