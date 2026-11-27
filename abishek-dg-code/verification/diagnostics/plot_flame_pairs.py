#!/usr/bin/env python3
"""Two curves per PNG: PeleC and one nodal DG degree. No PDF or simulation."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from full_field import Field,Thermodynamics,broken_curve

ROOT=Path(__file__).resolve().parents[2]
REFERENCE=ROOT/'verification/results/aswin_pelec_baseline_20261031_152952_788702/references/pelec_profiles.npz'

def load(path):
    with path.open() as stream:names=stream.readline().strip().split(',')
    return np.atleast_1d(np.loadtxt(path,delimiter=',',skiprows=1,dtype=[(name,'f8') for name in names]))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--degrees',default='0,1,2,3')
    p.add_argument('--zoom-mm',default='14,17')
    p.add_argument('--sampling',choices=['full','centres'],default='full')
    p.add_argument('--points-per-cell',type=int,default=129)
    args=p.parse_args(argv)
    campaign=args.campaign.resolve();manifest=json.loads((campaign/'manifest.json').read_text())
    degrees=[int(x) for x in args.degrees.split(',')]
    zoom=tuple(float(x) for x in args.zoom_mm.split(','))
    if len(zoom)!=2 or zoom[0]>=zoom[1]:p.error('Use --zoom-mm lower,upper')
    if args.points_per_cell<17:p.error('Use at least 17 points per cell')
    reference=args.reference or (campaign/'references/pelec_profiles.npz' if (campaign/'references/pelec_profiles.npz').is_file() else REFERENCE)
    reference=reference.resolve();ref=np.load(reference)
    for name in ['LiDryer.yaml','flame_initial.csv']:
        if hashlib.sha256((campaign/'references'/name).read_bytes()).digest()!=hashlib.sha256((reference.parent/name).read_bytes()).digest():
            p.error(f'Initial setup differs from the reference: {name}')
    output=(args.output or campaign/'nodal_pairs').resolve();output.mkdir(parents=True,exist_ok=True)
    thermo=Thermodynamics(campaign/'references/LiDryer.yaml') if args.sampling=='full' else None
    plt.rcParams.update({'font.size':12,'axes.titlesize':14,'axes.labelsize':12,'legend.fontsize':11,'lines.linewidth':1.8})
    pages=[]
    for degree in degrees:
        name=f'flame_p{degree}_nodal';case=manifest['cases'][name]
        directory=campaign/case.get('directory',name)
        status=json.loads((directory/'status.json').read_text())
        if not status['completed'] or abs(status['time_s']-1e-5)>1e-15:
            p.error(f'{name} is not a completed 10-microsecond reference comparison')
        if args.sampling=='full':
            field=Field(directory/'final.csv',degree,thermo)
            field.recovery_check()
            dense=field.at(np.linspace(0,1,args.points_per_cell))
            state={key:value.ravel() for key,value in dense.items()}
        else:
            state=load(directory/'final.csv');state=state[np.isclose(state['xi'],.5)]
        fluid_label=''
        if 'fluid_quadrature' in case:
            rule='Gauss' if case['fluid_quadrature']=='gauss' else 'GLL'
            fluid_label=f", {rule} {case['fluid_points']} fluid points"
        for field,key,label in [('pressure','p','Pressure - 101325 Pa [Pa]'),('velocity','u','Velocity [m/s]')]:
            for region,limits in [('full',(0,30)),('zoom',zoom)]:
                fig,ax=plt.subplots(figsize=(9,5.5),layout='constrained')
                offset=101325 if field=='pressure' else 0
                ax.plot(ref['final_x']*1000,ref['final_'+key]-offset,color='black',ls='--',label='PeleC, 1024 cells')
                x,y=broken_curve(dense['x']*1000,dense[key]-offset) if args.sampling=='full' else (state['x']*1000,state[key]-offset)
                ax.plot(x,y,color='#1465ae',label=f'DG p={degree}, nodal{fluid_label}')
                assert len(ax.lines)==2
                ax.set(xlim=limits,xlabel='x [mm]',ylabel=label,title=f'{field.capitalize()}: PeleC and nodal DG p={degree}')
                # Autoscale y to the visible region, not to off-screen waves.
                ys=[]
                for x,y in [(ref['final_x']*1000,ref['final_'+key]-offset),(state['x']*1000,state[key]-offset)]:
                    ys.extend(y[(x>=limits[0])&(x<=limits[1])])
                low,high=float(np.min(ys)),float(np.max(ys));pad=max((high-low)*.09,1e-5 if field=='pressure' else 1e-6)
                ax.set_ylim(low-pad,high+pad);ax.grid(alpha=.25);ax.legend(loc='best')
                fig.get_layout_engine().set(rect=(0,0,1,.94))
                sampling=f'{args.points_per_cell} points per DG cell; both interface traces' if args.sampling=='full' else 'DG cell-centre samples'
                fig.suptitle(f't = 10 microseconds | {sampling} | {region} domain',fontsize=10,y=.99)
                file=f'{field}_{region}_p{degree}_nodal.png';fig.savefig(output/file,dpi=170);plt.close(fig)
                pages.append(dict(field=field,region=region,degree=degree,file=file))
                print('PNG',output/file,flush=True)
    # Four panels per contact sheet; every panel still has exactly two curves.
    for field in ['pressure','velocity']:
        for region in ['full','zoom']:
            selected=[item for item in pages if item['field']==field and item['region']==region]
            if len(selected)!=4:continue
            width,height=1000,625;sheet=Image.new('RGB',(2*width,2*height),'white')
            for i,item in enumerate(selected):
                with Image.open(output/item['file']) as im:
                    im=im.convert('RGB');im.thumbnail((width,height));sheet.paste(im,((i%2)*width,(i//2)*height))
            sheet.save(output/f'{field}_{region}_all_degrees.png')
    (output/'plots.json').write_text(json.dumps(dict(reference=str(reference),time_s=1e-5,projection='nodal',sampling=args.sampling,points_per_cell=args.points_per_cell if args.sampling=='full' else 1,curves_per_plot=2,plots=pages),indent=2)+'\n')
    body=['<!doctype html><meta charset="utf-8"><title>Nodal flame comparisons</title>',
          '<style>body{font-family:system-ui;max-width:1100px;margin:24px auto}img{width:100%;height:auto}figure{margin:30px 0}</style>',
          f'<h1>Nodal flame: PeleC and one degree per plot</h1><p>Pressure is relative to 101325 Pa. All curves are at 10 microseconds. DG sampling: {sampling}. Element jumps are not bridged.</p>']
    for item in pages:body.append(f'<figure><figcaption>{item["field"]}, {item["region"]}, p={item["degree"]}</figcaption><a href="{item["file"]}"><img loading="lazy" src="{item["file"]}"></a></figure>')
    (output/'index.html').write_text('\n'.join(body))
    print('PAIR PLOTS',output,flush=True)

if __name__=='__main__':main()
