"""Offline, provenance-checked TGV reference curves and comparison figures."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import textwrap

import numpy as np

DATA = Path(__file__).resolve().parent/'data/references'
TITLES = {'kinetic_energy_star':'Kinetic energy K*', 'kinetic_decay_star':'Kinetic-energy decay -dK*/dt*',
    'enstrophy_star':'Enstrophy Omega*', 'enstrophy_growth':'Enstrophy / initial recorded value',
    'solenoidal_dissipation_star':'Solenoidal dissipation proxy*',
    'dilatational_dissipation_star':'Dilatational dissipation proxy*', 'T_max':'Maximum temperature [K]'}


def read_curve(spec, directory=DATA):
    filename = spec['file']
    if Path(filename).name != filename:
        raise ValueError('Reference filenames must stay inside the reference directory')
    path = directory/filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
        raise ValueError(f'Reference checksum mismatch: {filename}')
    with path.open(newline='') as stream:
        rows = [{k.strip():v for k,v in row.items()} for row in csv.DictReader(stream)]
    x = np.array([float(row[spec['x_column']]) for row in rows])
    y = np.array([float(row[spec['y_column']]) for row in rows])
    if len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all() or not (np.diff(x)>0).all():
        raise ValueError(f'Nonfinite or unordered reference data: {filename}')
    return dict(spec,x=x,y=y)


def load_reference(plan):
    family=plan.get('family','low_mach')
    registry=json.loads((DATA/'registry.json').read_text())
    dataset=next((d for d in registry['datasets'] if d['family']==family),None)
    if dataset is None:
        return dict(available=False,family=family,reason='No reference dataset registered for this family')
    reynolds=plan.get('reference_reynolds')
    if reynolds is None or not np.isclose(reynolds,dataset['reference_reynolds'],rtol=1e-6):
        return dict(available=False,family=family,reason='Reference Reynolds number does not match the setup')
    mach=plan.get('reference_mach')
    valid_mach=(mach is not None and (0<mach<=.15 if family=='low_mach' else
                 np.isclose(mach,.5,rtol=1e-6)))
    if not valid_mach:
        return dict(available=False,family=family,reason='Reference Mach number selection does not match the setup')
    return dict(available=True,family=family,dataset=dataset,
                curves=[read_curve(spec) for spec in dataset['curves']])


def clipped(x,y,start,end):
    """Include interpolated overlap boundaries; never extrapolate outside the table."""
    start,end=max(float(x[0]),float(start)),min(float(x[-1]),float(end))
    if end<start: return np.array([]),np.array([])
    t=np.unique(np.r_[start,x[(x>start)&(x<end)],end])
    return t,np.interp(t,x,y)


def our_series(record,quantity):
    data=record['data']
    if quantity=='kinetic_decay_star': return [('ours',record['rate'])]
    if quantity=='enstrophy_growth':
        keys=[key for key in ('enstrophy_star','enstrophy_lifted_star') if key in data]
        return [(('raw' if key=='enstrophy_star' else 'lifting-corrected'),data[key]/data[key][0])
                for key in keys if data[key][0]>0]
    if quantity=='enstrophy_star':
        return [('raw',data['enstrophy_star'])]+([('lifting-corrected',data['enstrophy_lifted_star'])]
                if 'enstrophy_lifted_star' in data else [])
    if quantity in ('solenoidal_dissipation_star','dilatational_dissipation_star'):
        base=quantity.removesuffix('_star')
        corrected=base+'_lifted_star'
        return [('raw',data[base]/record['dissipation_scale'])]+(
                [('lifting-corrected',data[corrected])] if corrected in data else [])
    return [('ours',data[quantity])] if quantity in data else []


def add_reference(ax,quantity,records):
    """Overlay available curves only over the simulated time interval."""
    seen=set(); added=False
    for record in records:
        reference=record['reference']
        if not reference['available']: continue
        dataset=reference['dataset']
        for curve in reference['curves']:
            identity=(dataset['id'],quantity)
            if curve['quantity']!=quantity or identity in seen: continue
            times=record['data']['time_star']
            same=[r for r in records if r['reference'].get('dataset',{}).get('id')==dataset['id']]
            start=min(r['data']['time_star'][0] for r in same)
            end=max(r['data']['time_star'][-1] for r in same)
            x,y=clipped(curve['x'],curve['y'],start,end)
            if len(x):
                ax.plot(x,y,'k--',lw=1.7,marker='o' if len(x)==1 else None,
                        label=dataset['label'],zorder=4)
                added=True
            seen.add(identity)
    return added


def comparison_plots(records,output):
    """Write full-reference and observed-window views, aligned CSVs, and provenance."""
    import matplotlib.pyplot as plt
    output=Path(output)
    reports=[]
    families=sorted({r['plan'].get('family','low_mach') for r in records})
    for family in families:
        runs=[r for r in records if r['plan'].get('family','low_mach')==family]
        available=[r for r in runs if r['reference']['available']]
        if not available:
            reports.append(dict(family=family,available=False,reasons=[r['reference']['reason'] for r in runs]))
            continue
        reference=available[0]['reference']; dataset=reference['dataset']; curves=reference['curves']
        fig,axes=plt.subplots(2,len(curves),figsize=(5*len(curves),7.5),squeeze=False,
                              constrained_layout=True)
        summary=dict(family=family,available=True,reference=dataset,extrapolated=False,runs=[])
        for column,curve in enumerate(curves):
            quantity=curve['quantity']
            axes[0,column].plot(curve['x'],curve['y'],'k--',lw=1.8,label=dataset['label'])
            add_reference(axes[1,column],quantity,available)
            for index,record in enumerate(available):
                t=record['data']['time_star']
                tag=f"{record['plan']['cells_per_axis']}³, p={record['plan']['degree']}"
                if any(r['plan'].get('correction','aswin')!='aswin' for r in records):
                    tag+=' '+record['plan'].get('correction','aswin')
                series=our_series(record,quantity)
                for label,values in series:
                    for ax in axes[:,column]:
                        ax.plot(t,values,color=f'C{index}',ls='--' if label=='raw' else '-',
                                label=tag+(' '+label if label!='ours' else ''))
                keep=(t>=curve['x'][0])&(t<=curve['x'][-1])
                entry=dict(folder=str(record['folder']),quantity=quantity,overlap_samples=int(keep.sum()),
                    overlap_star=[float(t[keep][0]),float(t[keep][-1])] if keep.any() else None)
                summary['runs'].append(entry)
                name=f'reference_aligned_{family}_{index}_{quantity}.csv'
                with (output/name).open('w',newline='') as stream:
                    writer=csv.writer(stream)
                    writer.writerow(['time_star','reference']+[label for label,_ in series])
                    for point in np.flatnonzero(keep):
                        writer.writerow([t[point],float(np.interp(t[point],curve['x'],curve['y']))]+
                                        [values[point] for _,values in series])
            for row,ax in enumerate(axes[:,column]):
                ax.set(title=TITLES[quantity]+(' | full reference' if row==0 else ' | simulated window'),
                       xlabel=r'Convective time $t^*=tU_0/L_0$')
                ax.grid(alpha=.25); ax.legend(fontsize=6.5)
            start=min(r['data']['time_star'][0] for r in available)
            end=max(r['data']['time_star'][-1] for r in available)
            axes[1,column].set_xlim(start,end)
            if end<curve['x'][0] or start>curve['x'][-1]:
                axes[1,column].text(.5,.08,'No reference samples overlap this short window',
                                    ha='center',transform=axes[1,column].transAxes,fontsize=8)
        fig.suptitle(f'TGV reference comparison | {family.replace("_"," ")}\n'+
                     '\n'.join(textwrap.wrap(dataset['comparison'],110)),fontsize=10)
        name='reference_comparison.png' if len(families)==1 else f'reference_comparison_{family}.png'
        fig.savefig(output/name,dpi=160,bbox_inches='tight'); plt.close(fig)
        summary['plot']=name
        reports.append(summary)
        destination=output/'reference_data'; destination.mkdir(exist_ok=True)
        for curve in curves: shutil.copy2(DATA/curve['file'],destination/curve['file'])
    (output/'reference_comparison.json').write_text(json.dumps(dict(schema_version=1,
        interpolation='Linear, restricted to common support; no endpoint extrapolation',
        comparisons=reports),indent=2,allow_nan=False)+'\n')
    return reports
