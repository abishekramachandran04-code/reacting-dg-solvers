#!/usr/bin/env python3
"""Run stock FLEXI and our nonreacting TGV at matched reference conditions.

FLEXI uses constant gamma/viscosity. Our material model is selectable, with
differences recorded rather than presented as an exact discretization match.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'verification/reference_suite'))
from common import launch, read_case, save


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degree',type=int,choices=(1,2,3),default=1)
    p.add_argument('--flux',choices=('lf','hllc'),default='lf')
    p.add_argument('--properties',choices=('cantera','constant'),default='cantera')
    p.add_argument('--gradients',choices=('conservative_chain_rule','nodal_primitive'),default='conservative_chain_rule')
    p.add_argument('--end-star',type=float,default=1.)
    p.add_argument('--ranks',type=int,default=4)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--flexi-source',type=Path,default=ROOT/'build/external/flexi-src')
    p.add_argument('--flexi-binary',type=Path,default=ROOT/'build/external/flexi-build/bin/flexi')
    p.add_argument('--binary',type=Path,default=ROOT/'build/reactive_euler_3d')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.end_star<=0 or a.ranks<1: p.error('Time and rank count must be positive')
    out=a.output.resolve()
    if out.exists() and any(out.iterdir()): p.error('Choose an empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ROOT/'verification/tgv/manifest.json').read_text())
    ref=next(x for x in manifest['cases'] if x['name']=='low_mach_lf_32')
    mesh=a.flexi_source/'regressioncheck/checks/tgv/split/CART_HEX_PERIODIC_008_mesh.h5'
    gamma,pr=ref['gamma_reference'],ref['prandtl_reference']
    flexi=out/'flexi'
    flexi.mkdir()
    shutil.copyfile(mesh,flexi/'mesh.h5')
    inp=flexi/'parameter.ini'
    inp.write_text(f'''ProjectName = comparison
Logging = F
OutputFormat = 0
WriteStateFiles = F
WriteErrorFiles = F
N = {a.degree}
GeometricNGeo = 1
NAnalyze = {max(5,2*a.degree+1)}
MeshFile = mesh.h5
useCurveds = F
Riemann = {a.flux}
etaBR2 = 2
IniExactFunc = 0
IniRefState = 1
RefState = (/1.,0.,0.,0.,{1/(gamma*.1**2):.17g}/)
MachNumber = 0.1
IniConstDens = F
kappa = {gamma:.17g}
Pr = {pr:.17g}
R = 1
Mu0 = 0.000625
TimeDiscMethod = standardrk3-3
tend = {a.end_star:.17g}
CFLscale = 0.7
DFLscale = 0.5
Analyze_dt = {min(.05,a.end_star):.17g}
CalcErrorNorms = F
nAnalyzeTestCase = 10
nWriteStats = 20
''')
    case=read_case(ROOT/'cases/tgv/low_mach_lf_32.prm')
    case['Mesh'].update(cells='8,8,8',degree=str(a.degree))
    case['Numerics']['flux']=a.flux
    case['Numerics']['viscous gradients']=a.gradients
    case['Physics']['br2 eta']='2'
    case['Physics']['property model']=a.properties
    tau=ref['flow_time_s']
    case['Time'].update(integrator='ssprk3',cfl='.8',**{
        'diffusion cfl':'.5','final time':format(a.end_star*tau,'.17g'),
        'dt max':format(.01*tau,'.17g')})
    case['Output'].update(snapshots='false',**{'csv snapshots':'false',
        'history every steps':'10','every steps':'100'})
    material = ('Our solver: Cantera temperature-dependent thermodynamics and transport'
                if a.properties=='cantera' else
                'Our solver: constant gamma/viscosity/Pr, passive species without molecular diffusion; reference energy offset retained')
    meta=dict(cells_per_axis=8,degree=a.degree,flux=a.flux,end_star=a.end_star,property_model=a.properties,
              viscous_gradients=a.gradients,
              ranks=a.ranks,reference=ref,flexi_input=str(inp),
              model_differences=['FLEXI: constant gamma, constant viscosity, fixed Prandtl',
                  material,
                  'FLEXI: low-storage RK3-3; our solver: SSPRK3',
                  'Different DG viscous formulations/aliasing can produce resolution-dependent differences'],
              purpose='Nonreacting cross-code comparison; not an identical-model regression')
    if not a.dry_run:
        snapshot=out/'our_solver'
        shutil.copy2(a.binary,snapshot)
        a.binary=snapshot
        meta['flexi_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.flexi_source,text=True).strip()
        meta['flexi_dirty']=subprocess.check_output(['git','status','--porcelain'],cwd=a.flexi_source,text=True).strip()
        meta['binary_sha256']=digest(a.binary)
        meta['flexi_binary_sha256']=digest(a.flexi_binary)
        env=os.environ.copy()
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',DEAL_II_NUM_THREADS='1',
                   OMPI_ALLOW_RUN_AS_ROOT='1',OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1')
        start=time.perf_counter()
        with (flexi/'run.log').open('w') as log:
            subprocess.run(['mpirun','--bind-to','none','-np',str(a.ranks),
                            str(a.flexi_binary.resolve()),inp.name],cwd=flexi,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        meta['flexi_wall_seconds']=time.perf_counter()-start
        start=time.perf_counter()
        meta['our_status']=launch(a.binary,case,out/'ours',a.ranks)
        meta['our_wall_seconds']=time.perf_counter()-start
        meta['our_configuration']=json.loads((out/'ours/configuration.json').read_text())
        with (flexi/'comparison_TGVAnalysis.csv').open() as f:
            raw=list(csv.reader(line for line in f if line.strip() and not line.startswith('#')))
        numeric=[]
        for row in raw:
            try: numeric.append([float(x) for x in row])
            except ValueError: pass
        fx=np.array(numeric)
        with (out/'ours/tgv_history.csv').open() as f:
            ours=list(csv.DictReader(f))
        t=np.array([float(x['time_star']) for x in ours])
        k=np.array([float(x['kinetic_energy_star']) for x in ours])
        # FLEXI output: time, DR_S, DR_Sd+DR_p, incompressible K, density-weighted K, ...
        fk=np.interp(t,fx[:,0],fx[:,4])
        comparison=np.c_[t,k,fk,k-fk]
        np.savetxt(out/'kinetic_energy_comparison.csv',comparison,delimiter=',',
                   header='time_star,our_K_star,flexi_K_star,difference',comments='')
        meta['kinetic_energy']=dict(our_initial=float(k[0]),flexi_initial=float(fx[0,4]),
            our_final=float(k[-1]),flexi_final=float(fx[-1,4]),
            max_abs_difference=float(np.max(np.abs(k-fk))),
            final_relative_to_initial_difference=float((k[-1]-fk[-1])/k[0]))
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(7,4))
            ax.plot(t,k,label=f'Our solver ({a.properties}, SSPRK3)')
            ax.plot(fx[:,0],fx[:,4],'--',label='Stock FLEXI (constant properties, RK3-3)')
            ax.set(xlabel='Convective time',ylabel='Normalized kinetic energy',title=f'8³ cells, p={a.degree}, {a.flux.upper()}')
            ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
            fig.savefig(out/'kinetic_energy_comparison.png',dpi=160)
            plt.close(fig)
        except ImportError: pass
    save(out/'comparison.json',meta)
    print(json.dumps(meta,indent=2),flush=True)


if __name__=='__main__': main()
