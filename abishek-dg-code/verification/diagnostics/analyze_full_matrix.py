#!/usr/bin/env python3
"""Analyze/plot whole saved DG fields. Never advances either solver."""
import argparse
from pathlib import Path
import html
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from full_field import Field,Thermodynamics,broken_curve,load

PLOTS=[('p','Pressure - 101325 Pa [Pa]',101325.),('u','Velocity [m/s]',0.),
       ('T','Temperature [K]',0.),('m','Mass flux [kg/(m2 s)]',0.),('Y_OH','OH mass fraction',0.)]


def read(path):return json.loads(Path(path).read_text())
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def point_errors(profile,ref,mask):
    result={}
    for key in ['rho','m','u','T','p','Y_H2','Y_O2','Y_H2O','Y_OH']:
        target=np.interp(profile['x'].ravel(),ref['final_x'],ref['final_'+key]).reshape(profile['x'].shape)
        delta=profile[key]-target
        values=abs(delta[mask]);i=int(np.argmax(values))
        result[key]=dict(max_abs=float(values[i]),rms_samples=float(np.sqrt(np.mean(delta[mask]**2))),
                         x_mm=float(1000*profile['x'][mask][i]))
    return result


def range_metrics(profile,mask):
    values=profile['p'][mask]-101325
    return dict(min_Pa=float(values.min()),max_Pa=float(values.max()),
                max_abs_Pa=float(abs(values).max()))


def pair_plot(file,title,profile,refx,refy,key,label,offset,limits,caption):
    fig,ax=plt.subplots(figsize=(9,5.5),layout='constrained')
    ax.plot(refx*1000,refy-offset,'k--',lw=1.4,label='Reference',zorder=3)
    x,y=broken_curve(profile['x']*1000,profile[key]-offset)
    ax.plot(x,y,color='#1465ae',lw=1.1,label='DG: full within-cell reconstruction')
    assert len(ax.lines)==2
    ys=np.r_[refy[(refx*1000>=limits[0])&(refx*1000<=limits[1])]-offset,
             profile[key][(profile['x']*1000>=limits[0])&(profile['x']*1000<=limits[1])]-offset]
    low,high=float(np.nanmin(ys)),float(np.nanmax(ys));pad=max(.08*(high-low),1.e-12)
    ax.set(xlim=limits,ylim=(low-pad,high+pad),xlabel='x [mm]',ylabel=label,title=title)
    ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,4),useOffset=False)
    ax.grid(alpha=.25);ax.legend(fontsize=10)
    fig.get_layout_engine().set(rect=(0,0,1,.94));fig.suptitle(caption,fontsize=9,y=.99)
    fig.savefig(file,dpi=160);plt.close(fig)


def plot_violations(campaign):
    campaign=Path(campaign).resolve();output=campaign/'full_field'
    metrics=read(output/'full_field_metrics.json');extra=[]
    for key,entry in metrics.items():
        violations=entry.get('exact_final_species_minima',{}).get('violations',[])
        if not violations:continue
        campaign_name,case_name=key.split('/')
        inner=read(campaign/campaign_name/'manifest.json');config=inner['cases'][case_name]
        directory=campaign/campaign_name/config.get('directory',case_name)
        thermo=Thermodynamics(directory.parent/'references/LiDryer.yaml')
        field=Field(directory/'final.csv',entry['degree'],thermo)
        ref=dict(np.load(directory.parent/'references/pelec_profiles.npz'))
        folder=output/campaign_name/case_name
        for species in sorted({v['species'] for v in violations}):
            bad=min((v for v in violations if v['species']==species),key=lambda v:v['Y_min'])
            j=bad['cell'];xi=np.linspace(max(0,bad['xi']-.06),min(1,bad['xi']+.06),1001)
            U=np.polynomial.legendre.legvander(2*xi-1,entry['degree'])@field.coeff[j]
            profile=thermo.recover(U[None,:,:]);profile['x']=field.left[j]+(field.right[j]-field.left[j])*xi[None,:]
            file=f'Y_{species}_interior_undershoot.png'
            pair_plot(folder/file,f'{campaign_name}, p={entry["degree"]}: {species} interior undershoot',
                profile,ref['final_x'],ref['final_Y_'+species],'Y_'+species,f'{species} mass fraction',0.,
                (float(profile['x'].min()*1000),float(profile['x'].max()*1000)),
                f'Raw DG polynomial | minimum={bad["Y_min"]:.4g} | admissibility tolerance=-1e-12')
            # Independent interpolation using exactly p+1 archived samples
            # checks that the tiny negative minimum is not a least-squares artefact.
            indices=np.rint(np.linspace(0,field.a.shape[1]-1,entry['degree']+1)).astype(int)
            points=2*field.a['xi'][j,indices]-1
            density=field.a['rho'][j,indices]
            q=density*field.a['Y_'+species][j,indices]
            rho_coeff=np.linalg.solve(np.polynomial.legendre.legvander(points,entry['degree']),density)
            q_coeff=np.linalg.solve(np.polynomial.legendre.legvander(points,entry['degree']),q)
            z=2*bad['xi']-1
            alternate=float(np.polynomial.legendre.legval(z,q_coeff)/np.polynomial.legendre.legval(z,rho_coeff))
            extra.append(dict(case=key,species=species,path=str((folder/file).relative_to(output)),
                              minimum=bad['Y_min'],independent_interpolation_value_at_minimum=alternate))
    save(output/'species_undershoot_checks.json',extra)
    index=output/'index.html';body=index.read_text()
    marker='<!-- species-undershoot-details -->'
    body=body.split(marker)[0]+marker+'\n<h2>Interior species undershoots</h2>\n'
    for item in extra:
        body+=f'<figure><figcaption>{html.escape(item["case"])}: {item["species"]}</figcaption><a href="{item["path"]}"><img src="{item["path"]}"></a></figure>\n'
    index.write_text(body)
    print('SPECIES EXTREMA CHECKS',extra,flush=True)


def analyze(campaign,points=129):
    campaign=Path(campaign).resolve();matrix=read(campaign/'matrix.json')
    if matrix['mode']!='full':raise ValueError('Use a completed full campaign, not smoke')
    output=campaign/'full_field';output.mkdir(exist_ok=True)
    summary={};pages=[]
    lines=['# Full-field diagnosis of the completed correction matrix','',
        f'Conservative polynomials are reconstructed from every saved within-cell sample and evaluated at {points} points per element, including both traces.',
        'Pressure/temperature are recovered offline using the identical NASA-7 coefficients and molecular weights from the frozen Cantera mechanism.',
        'Recovery is checked against the saved C++/Cantera states before using the reconstructed fields. No solver source or trajectory is changed.',
        'Legendre polynomial roots also locate the minima of every species mass fraction over each complete final element.',
        'Reference pointwise errors use linear interpolation of PeleC cell-centred data, which is not a pointwise-exact reference.',
        'A separate conservative-cell-average comparison integrates DG conservative fields over the PeleC cells before applying the EOS.',
        'PeleC bulk viscosity and fitted transport differences remain. Pressure ranges below are relative to 101325 Pa.','',
        '| Case | Cells | p | Initial full-field pressure range [Pa] | Final full-field pressure range [Pa] | Worst full-field T error [K] |',
        '|---|---:|---:|---|---|---:|']
    for name,config in matrix['campaigns'].items():
        inner=read(campaign/name/'manifest.json');thermo=Thermodynamics(campaign/name/'references/LiDryer.yaml')
        reference=None
        if config['case']=='flame':
            reference=dict(np.load(campaign/name/'references/pelec_profiles.npz'))
            reference['final_m']=reference['final_rho']*reference['final_u']
            reference['initial_m']=reference['initial_rho']*reference['initial_u']
        for key,run in inner['cases'].items():
            fullkey=name+'/'+key
            if run['status']!='completed':summary[fullkey]=dict(execution=run['status']);continue
            directory=campaign/name/run.get('directory',key);status=read(directory/'status.json')
            end=.0002 if config['case']=='ignition' else 1e-5
            if not status['completed'] or abs(status['time_s']-end)>1e-14:raise ValueError('Incomplete interval: '+fullkey)
            degree=run['degree'];folder=output/name/key;folder.mkdir(parents=True,exist_ok=True)
            initial_field=Field(directory/'initial.csv',degree,thermo)
            final_field=Field(directory/'final.csv',degree,thermo)
            xi=np.linspace(0,1,points)
            initial=initial_field.at(xi);final=final_field.at(xi)
            entry=dict(case=config['case'],cells=config['cells'],degree=degree,status=status,
                       reconstruction_validation=dict(initial=initial_field.recovery_check(),final=final_field.recovery_check()),
                       exact_final_species_minima=final_field.exact_species_minima(),
                       final_invalid_dense_samples=int(np.count_nonzero(~final['valid'])))
            domain=np.ones(final['x'].shape,dtype=bool)
            flame=(final['x']>=.014)&(final['x']<=.017)
            entry['initial_domain_pressure']=range_metrics(initial,domain)
            entry['final_domain_pressure']=range_metrics(final,domain)
            if config['case']=='flame':
                entry['initial_flame_pressure']=range_metrics(initial,flame)
                entry['final_flame_pressure']=range_metrics(final,flame)
                entry['domain_pointwise_errors']=point_errors(final,reference,domain)
                entry['flame_pointwise_errors']=point_errors(final,reference,flame)
                av=final_field.reference_cell_averages(reference['final_x'])
                entry['reference_cell_average_errors']={field:float(np.max(abs(av[field]-reference['final_'+field])))
                    for field in ['rho','m','u','T','p','Y_H2','Y_O2','Y_H2O','Y_OH']}
                entry['cell_average_note']='rho/m/species densities are conservatively averaged; u,T,p,Y are derived from that averaged conservative state, not averaged primitive quantities.'
                np.savez_compressed(folder/'reference_cell_averages.npz',**av)
                for field,label,offset in PLOTS:
                    for region,limits in [('full',(0,30)),('zoom',(14,17))]:
                        filename=f'{field}_{region}_full_field.png'
                        pair_plot(folder/filename,f'{name}, p={degree}: {label}',final,
                            reference['final_x'],reference['final_'+field],field,label,offset,limits,
                            't=10 microseconds | Both DG traces retained; no line drawn across element interfaces')
                        pages.append(dict(case=name,degree=degree,field=field,region=region,path=str((folder/filename).relative_to(output))))
                filename='p_initial_zoom_full_field.png'
                pair_plot(folder/filename,f'{name}, p={degree}: projected initial pressure',initial,
                    reference['initial_x'],reference['initial_p'],'p',PLOTS[0][1],101325.,(14,17),
                    't=0 | After the configured initial correction | Full DG reconstruction')
                pages.append(dict(case=name,degree=degree,field='p_initial',region='zoom',path=str((folder/filename).relative_to(output))))
                temp_error=entry['domain_pointwise_errors']['T']['max_abs']
                first=entry['initial_flame_pressure'];last=entry['final_flame_pressure']
            else:
                ref=load(directory.parent/'references/ignition_reference.csv')
                entry['final_reference_errors']={field:float(np.max(abs(final[field]-ref[field][-1])))
                    for field in ['rho','T','p','Y_H2','Y_O2','Y_H2O','Y_OH']}
                entry['final_spatial_T_spread_K']=float(np.ptp(final['T']))
                entry['final_max_abs_velocity_m_s']=float(np.max(abs(final['u'])))
                details=read(campaign/name/'summary.json')[key]
                entry['logged_history_T_envelope_error_K']=details['T_envelope_error_vs_interpolated_reactor_K']
                entry['max_logged_spatial_T_spread_K']=details['max_spatial_T_spread_K']
                # states.csv includes a string event column; use structured genfromtxt.
                states=np.atleast_1d(np.genfromtxt(directory/'states.csv',delimiter=',',names=True,dtype=None,encoding='utf8'))
                history=states[((states['event']=='before_rhs')&(states['stage']==0))|(states['event']=='final')]
                history=np.sort(history,order='time')
                for field,label in [('T','Temperature [K]'),('p','Pressure [Pa]')]:
                    fig,ax=plt.subplots(figsize=(9,5.5),layout='constrained')
                    target=np.interp(history['time'],ref['time'],ref[field])
                    y=.5*(history[field+'_min']+history[field+'_max'])
                    ax.plot(history['time']*1e6,target,'k--',label='Cantera reactor')
                    ax.plot(history['time']*1e6,y,label='DG: spatial envelope midpoint')
                    assert len(ax.lines)==2
                    ax.set(xlabel='Time [microseconds]',ylabel=label,title=f'{name}, p={degree}: history')
                    ax.grid(alpha=.25);ax.legend();filename=field+'_history.png'
                    fig.savefig(folder/filename,dpi=160);plt.close(fig)
                    pages.append(dict(case=name,degree=degree,field=field+'_history',region='time',path=str((folder/filename).relative_to(output))))
                for field,label,offset in [PLOTS[0],PLOTS[1],PLOTS[2],PLOTS[4]]:
                    target=0. if field=='u' else ref[field][-1]
                    title_label='analytic rest state' if field=='u' else 'uniform Cantera reactor state'
                    if field!='u':
                        offset=target
                        label={'p':'Pressure - reactor reference [Pa]',
                               'T':'Temperature - reactor reference [K]',
                               'Y_OH':'OH mass fraction - reactor reference'}[field]
                    filename=field+'_spatial_full_field.png'
                    pair_plot(folder/filename,f'{name}, p={degree}: final {field}',final,
                        np.array([final['x'].min(),final['x'].max()]),np.array([target,target]),
                        field,label,offset,(float(final['x'].min()*1000),float(final['x'].max()*1000)),
                        't=200 microseconds | Reference: '+title_label+' | Entire DG field')
                    pages.append(dict(case=name,degree=degree,field=field,region='space',path=str((folder/filename).relative_to(output))))
                temp_error=entry['logged_history_T_envelope_error_K']
                first=entry['initial_domain_pressure'];last=entry['final_domain_pressure']
            np.savez_compressed(folder/'full_final_profile.npz',**final)
            save(folder/'metrics.json',entry);summary[fullkey]=entry
            lines.append(f"| {config['case']} | {config['cells']} | {degree} | {first['min_Pa']:.6g} to {first['max_Pa']:.6g} | {last['min_Pa']:.6g} to {last['max_Pa']:.6g} | {temp_error:.6g} |")
            print('FULL FIELD',fullkey,'final pressure',last,'Ymin',entry['exact_final_species_minima']['minimum_mass_fraction'],flush=True)
            save(output/'full_field_metrics.json',summary)
    save(output/'plots.json',dict(points_per_cell=points,curves_per_plot=2,plots=pages))
    (output/'FULL_FIELD_REPORT.md').write_text('\n'.join(lines)+'\n')
    for field,region in [('p','zoom'),('p','full'),('p_initial','zoom'),('T','zoom'),('u','zoom'),('m','zoom')]:
        items=[v for v in pages if v['field']==field and v['region']==region and v['case'].startswith('flame')]
        if len(items)!=6:continue
        items.sort(key=lambda v:(v['degree'],v['case']))
        w,h=1000,625;sheet=Image.new('RGB',(2*w,3*h),'white')
        for i,item in enumerate(items):
            with Image.open(output/item['path']) as im:
                im=im.convert('RGB');im.thumbnail((w,h));sheet.paste(im,((i%2)*w,(i//2)*h))
        sheet.save(output/f'{field}_{region}_all_degrees_full_field.png')
    page=['<!doctype html><meta charset="utf-8"><title>Entire DG fields</title>',
        '<style>body{font-family:system-ui;max-width:1100px;margin:24px auto}img{width:100%;height:auto}figure{margin:30px 0}</style>',
        '<h1>Entire DG fields: all degrees and both meshes</h1>',
        f'<p>{points} points per element, including both interface traces. Each plot contains exactly two datasets. No PDF.</p>',
        '<p><a href="FULL_FIELD_REPORT.md">Full-field report</a> | <a href="full_field_metrics.json">Metrics</a></p>']
    for item in pages:
        title=f"{item['case']}, p={item['degree']}: {item['field']}, {item['region']}"
        page.append(f'<figure><figcaption>{html.escape(title)}</figcaption><a href="{item["path"]}"><img loading="lazy" src="{item["path"]}"></a></figure>')
    (output/'index.html').write_text('\n'.join(page));plot_violations(campaign)
    print('FULL FIELD RESULTS',output,flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path);parser.add_argument('--points-per-cell',type=int,default=129)
    parser.add_argument('--violations-only',action='store_true')
    args=parser.parse_args()
    if args.points_per_cell<17:parser.error('Use at least 17 points per cell')
    if args.violations_only:plot_violations(args.campaign)
    else:analyze(args.campaign,args.points_per_cell)
