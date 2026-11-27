#!/usr/bin/env python3
"""Reproduce digitized TGV tables from the cited PDFs; plotting needs no PDF tools."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pdfplumber
from PIL import Image
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_table(folder, name, x, y):
    values = np.column_stack((x, y))
    assert np.isfinite(values).all() and len(x) > 30 and np.all(np.diff(x) > 0)
    path = folder/name
    np.savetxt(path, values, delimiter=',', header='time_star,value', comments='', fmt='%.12g')
    return dict(file=name, sha256=sha(path), x_column='time_star', y_column='value',
                time_range_star=[float(x[0]), float(x[-1])], samples=len(x))


def vector_curve(pdf, page_number, index, panel_y, ymax):
    page = pdf.pages[page_number-1]
    curve = page.curves[index]
    assert np.allclose(curve['stroking_color'], [.61961,.00392,.25882], atol=1e-5)
    lines = [line for line in page.lines if line['stroking_color'] == .75
             and line['x0'] > 270 and panel_y[0] < line['top'] < panel_y[1]]
    left, right = min(line['x0'] for line in lines), max(line['x1'] for line in lines)
    top, bottom = min(line['top'] for line in lines), max(line['bottom'] for line in lines)
    points = np.array(curve['pts'])
    x = 20*(points[:,0]-left)/(right-left)
    y = ymax*(bottom-points[:,1])/(bottom-top)
    assert (x >= 0).all() and (x <= 20).all() and (y >= -1e-12).all()
    return x, y, dict(page=page_number, curve_index=index,
        axes_pdf_points=[left,top,right,bottom], ordinate_range=[0,ymax],
        method='PDF polyline vertices; linear axes, no smoothing or extrapolation')


def raster_curve(image, ordinate_limits, initial, remove_horizontal=None, remove_vertical=None):
    pixels = np.array(image.convert('RGB')).astype(float)
    dark = (pixels.max(2)-pixels.min(2) < 8) & (pixels.max(2) < 85)
    def centers(indices):
        return [int(round(group.mean())) for group in np.split(indices,np.where(np.diff(indices)>1)[0]+1)]
    horizontal = centers(np.flatnonzero(dark.sum(1) > .65*image.width))
    vertical = centers(np.flatnonzero(dark.sum(0) > .6*image.height))
    assert len(horizontal) == len(vertical) == 2
    top,bottom = horizontal; left,right = vertical
    orange = np.max(np.abs(pixels-np.array([217,83,25])),axis=2) < 12
    ymin,ymax = ordinate_limits
    def row(value): return bottom-(value-ymin)/(ymax-ymin)*(bottom-top)
    if ymin>0:
        # Remove the *observed* long dashed guides, not an approximate position
        # inferred from their rounded annotations. They are not time histories.
        guide_rows=np.flatnonzero(orange[top:bottom,left:right].sum(1)>.3*(right-left))+top
        guide_columns=np.flatnonzero(orange[top:bottom,left:right].sum(0)>.15*(bottom-top))+left
        for center in guide_rows:
            orange[max(0,center-2):center+3,:]=False
        for center in guide_columns:
            if center>left+.1*(right-left): orange[:,center-2:center+3]=False
    if remove_horizontal is not None:
        center = round(row(remove_horizontal))
        orange[max(0,center-10):center+11,:] = False
    if remove_vertical is not None:
        center = round(left+remove_vertical/10*(right-left))
        orange[:,center-9:center+10] = False
    previous = row(initial)
    coordinates = []
    # Track the orange Case-2 curve, excluding the separate dashed guide lines.
    # Nearby disconnected legend/text strokes are rejected by continuity.
    for x in range(left,right+1,2):
        candidates = np.flatnonzero(orange[top:bottom+1,x])+top
        if not len(candidates): continue
        groups = np.split(candidates,np.where(np.diff(candidates)>1)[0]+1)
        group = min(groups,key=lambda segment: abs(float(np.median(segment))-previous))
        y = float(np.median(group))
        last_column=left+coordinates[-1][0]/10*(right-left) if coordinates else x
        tolerance=100 if ymin==0 or x<left+.1*(right-left) else max(12,2*(x-last_column))
        if coordinates and abs(y-previous)>tolerance: continue
        previous=y
        coordinates.append((10*(x-left)/(right-left),ymin+(bottom-y)/(bottom-top)*(ymax-ymin)))
    values=np.array(coordinates)
    return values[:,0],values[:,1],dict(axes_pixels=[left,top,right,bottom],
        image_size=list(image.size),method='Raster color/continuity digitization of orange Case 2',
        uncertainty='Approximate plotted line centers; finite stroke/pixel precision, not author raw data',
        guide_removal='Long dashed guide rows/columns excluded; continuity rejects detached text/legend strokes')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compressible-pdf',type=Path,required=True)
    parser.add_argument('--reacting-pdf',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=HERE/'data/references')
    args=parser.parse_args()
    folder=args.output; folder.mkdir(parents=True,exist_ok=True)
    incompressible=folder/'incompressible_re1600.csv'
    assert sha(incompressible)=='7b4195843f2baa1c4f802115a26772c463c97aaea37f5149b61fe3b73da92efc'
    datasets=[]
    low=dict(id='flexi_incompressible_re1600', family='low_mach',
        label='Incompressible DNS (FLEXI-distributed)',source_url=
        'https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/tutorials/taylorgreenvortex/dns.csv',
        source_kind='Published numerical table',reference_reynolds=1600.,reference_mach=0.,
        comparison='Incompressible-limit comparison; our low-Mach and material models can differ.',
        notes=['The source table does not identify its generating grid; none is inferred.',
               'Reference enstrophy is incompressible/unweighted. Raw and lifted DG norms remain distinct.'],curves=[])
    for quantity,column in [('kinetic_energy_star','Kinetic Energy Incompressible'),
                            ('kinetic_decay_star','Dissipation Rate Incompressible'),
                            ('enstrophy_star','Enstrophy')]:
        low['curves'].append(dict(quantity=quantity,file=incompressible.name,sha256=sha(incompressible),
            x_column='Time',y_column=column))
    datasets.append(low)
    comp=dict(id='dzanic_m05_re1600',family='compressible',label='Dzanic et al., M=0.5, Re=1600 (digitized)',
        source_url='https://arxiv.org/abs/2507.07213',pdf_url='https://tarikdzanic.org/docs/tgvboltzmann.pdf',
        title='Direct numerical simulations of the supersonic Taylor-Green vortex via the Boltzmann equation',
        source_pdf_sha256=sha(args.compressible_pdf),source_kind='Digitized published PDF polylines',
        reference_reynolds=1600.,reference_mach=.5,
        comparison='Same reference Mach/Re; Boltzmann reference and Cantera Navier-Stokes material models differ.',
        notes=['Figures 4(b), 5(b), 6(b): the M=0.5 curves, not the supersonic curves.',
               'Reference uses Pr=0.71 and Sutherland viscosity with reference temperature 273 K; ours uses Cantera at 350 K.',
               'Reference spatial resolution is 512^3 DOFs (64^3 elements, eighth-order method).',
               'Solenoidal/dilatational quantities are the corresponding gradient proxies, not kinetic-energy decay.',
               'No reference enstrophy is inferred by dividing variable-viscosity dissipation by a constant viscosity.'],curves=[])
    with pdfplumber.open(args.compressible_pdf) as pdf:
        for quantity,page,index,yrange,ymax,figure in [
            ('kinetic_energy_star',12,12,(60,190),.15,'4(b)'),
            ('solenoidal_dissipation_star',12,28,(430,565),.012,'5(b)'),
            ('dilatational_dissipation_star',13,12,(65,195),.001,'6(b)')]:
            x,y,extraction=vector_curve(pdf,page,index,yrange,ymax)
            curve=write_table(folder,f'compressible_m05_{quantity}.csv',x,y)
            curve.update(quantity=quantity,figure=figure,extraction=extraction)
            comp['curves'].append(curve)
    datasets.append(comp)
    reacting=dict(id='xu_chen_case2',family='reacting',label='Xu & Chen, Case 2 (digitized context)',
        source_url='https://arxiv.org/html/2302.07006v1',pdf_url='https://arxiv.org/pdf/2302.07006v1',
        source_pdf_sha256=sha(args.reacting_pdf),source_kind='Digitized published raster figures',
        reference_reynolds=1600.,reference_mach=None,
        comparison='Literature context: reference chemistry, cold temperature, velocity and Damkohler number differ.',
        notes=['Case 2 uses Boivin chemistry, cold gas at 300 K, U0=25 m/s and L0=1 mm; our adapted case uses Li-Dryer, 350 K and M0=0.5.',
               'Figure 4 gives peak-normalized enstrophy only. Compare growth relative to the earliest recorded value; absolute DNS enstrophy is unavailable.',
               'Figure 5 uses chemical time. Case-2 tau_flow/tau_chem=0.8, so t_star=(t/tau_chem)/0.8.',
               'Temperature is compared in kelvin without rescaling it to fit our result.',
               'These curves are contextual comparisons, not matched-case error targets.'],curves=[])
    reader=PdfReader(args.reacting_pdf)
    im=Image.open(BytesIO(reader.pages[10].images[0].data))
    x,y,extraction=raster_curve(im,(0,1.2),.073,remove_vertical=6.4)
    y=y/y[0]
    curve=write_table(folder,'reacting_case2_enstrophy_growth.csv',x,y)
    curve.update(quantity='enstrophy_growth',figure='4',extraction=extraction)
    reacting['curves'].append(curve)
    im=Image.open(BytesIO(reader.pages[11].images[0].data))
    x,y,extraction=raster_curve(im,(1300,2300),1940,remove_horizontal=2050,remove_vertical=5.12)
    x=x/.8
    curve=write_table(folder,'reacting_case2_temperature.csv',x,y)
    curve.update(quantity='T_max',figure='5',extraction=extraction)
    reacting['curves'].append(curve)
    datasets.append(reacting)
    (folder/'registry.json').write_text(json.dumps(dict(schema_version=1,datasets=datasets),indent=2)+'\n')
    print(json.dumps(datasets,indent=2))


if __name__=='__main__': main()
