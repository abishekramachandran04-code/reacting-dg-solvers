#!/usr/bin/env python3
"""Compare eight time integrators on the frozen ignition and flame baselines.

No reference solver is rerun. Smoke mode takes exactly five macrosteps per case.
"""
import argparse
import importlib.util
from datetime import datetime
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reference_suite'))
from common import ROOT,check_data,launch,read,save,sha

SCHEMES={
    'lserk2':('lserk2','chemistry'),
    'ssprk3':('ssprk3','chemistry'),
    'imex_chemistry':('imex','chemistry'),
    'imex_coupled':('imex','coupled'),
    'strang_ssprk3_bdf':('strang_ssprk3_bdf','chemistry'),
    'strang_ssprk3_lserk2':('strang_ssprk3_lserk2','chemistry'),
    'strang_imex_bdf':('strang_imex_bdf','chemistry'),
    'strang_imex_lserk2':('strang_imex_lserk2','chemistry'),
}

# Audited predecessor: this update changes reporting frequency and permits
# resuming with that reporting change; solver/source/reference checks remain.
REPORTING_PREDECESSORS={'091a06352e7654a6e9a54e8e45c466f39e02a08a8d954027f80829d8e909d939'}
REPORTING_OPTIONS={'progress_every','ignition_progress_every'}

def progress_stride(args,case):
    if case=='ignition' and args.ignition_progress_every is not None:
        return args.ignition_progress_every
    if args.progress_every is not None:return args.progress_every
    return 1000 if case=='ignition' else 100

def compatible_resume(manifest,config,binary_hash,hashes):
    settings=lambda values:{k:v for k,v in values.items() if k not in REPORTING_OPTIONS}
    previous=dict(manifest['source_sha256'])
    driver=Path(__file__).relative_to(ROOT).as_posix()
    if previous.get(driver) in REPORTING_PREDECESSORS:previous[driver]=hashes[driver]
    return (settings(manifest['configuration'])==settings(config) and
            manifest['binary_sha256']==binary_hash and previous==hashes)

def analyze_output(output):
    # Other verification folders also have analyze.py. Load this driver's
    # module by path rather than relying on shared sys.path ordering.
    spec=importlib.util.spec_from_file_location('time_integration_analysis',HERE/'analyze.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.analyze(output)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['smoke','full'],default='smoke')
    p.add_argument('--case',choices=['both','ignition','flame'],default='both')
    p.add_argument('--schemes',default=','.join(SCHEMES))
    p.add_argument('--degrees',default='3')
    p.add_argument('--ignition-cells',type=int,default=4)
    p.add_argument('--flame-cells',type=int,default=512)
    p.add_argument('--ignition-ranks',type=int,default=1)
    p.add_argument('--flame-ranks',type=int,default=4)
    p.add_argument('--ignition-time',type=float,default=2e-4)
    p.add_argument('--flame-time',type=float,default=1e-5)
    p.add_argument('--cfl',type=float,default=.15)
    p.add_argument('--dt-max',type=float,default=float('inf'))
    p.add_argument('--fixed-dt',type=float,default=0.,help='0: adaptive minimum for the operators actually treated explicitly')
    p.add_argument('--bdf-rtol',type=float,default=1e-10)
    p.add_argument('--bdf-atol',type=float,default=1e-15)
    p.add_argument('--bdf-step-statistics',action='store_true',help='Collect expensive per-reactor CVODE step counts')
    p.add_argument('--chemistry-estimator',choices=['cantera_bound','cantera_bound_dg','cantera','finite_difference'],
                   default='cantera_bound',help='cantera_bound_dg reproduces the previous support-coordinate rate bound')
    p.add_argument('--progress-every',type=int,default=None,
                   help='Override reporting for both cases; defaults are ignition 1000, flame 100')
    p.add_argument('--ignition-progress-every',type=int,default=None,
                   help='Ignition-only reporting override, e.g. 10000')
    p.add_argument('--build',type=Path,default=ROOT/'build-cantera')
    p.add_argument('--data',type=Path,default=HERE.parent/'reference_suite/data')
    p.add_argument('--output',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--analyze-only',action='store_true')
    a=p.parse_args(argv)
    if a.analyze_only:
        if not a.output:p.error('--analyze-only requires --output')
        analyze_output(a.output);return
    schemes=a.schemes.split(',');degrees=[int(v) for v in a.degrees.split(',')]
    if not schemes or any(s not in SCHEMES for s in schemes):p.error('Unknown scheme; choose '+','.join(SCHEMES))
    if not degrees or any(v<0 or v>8 for v in degrees):p.error('Degrees must be 0--8')
    if min(a.ignition_ranks,a.flame_ranks)<1 or a.ignition_cells<a.ignition_ranks or a.flame_cells<a.flame_ranks:
        p.error('Each active MPI rank requires at least one cell')
    if not (0<a.ignition_time<=2e-4 and 0<a.flame_time<=1e-5 and a.cfl>0 and a.dt_max>0 and a.fixed_dt>=0
            and a.bdf_rtol>0 and a.bdf_atol>0 and
            all(v is None or v>=1 for v in [a.progress_every,a.ignition_progress_every])):
        p.error('Invalid time/settings, or requested interval exceeds the frozen reference')
    if a.resume and not a.output:p.error('--resume requires --output')
    binary=(a.build/'reactive_reference_benchmark').resolve()
    if not binary.is_file():p.error('Build reactive_reference_benchmark first')
    output=(a.output or ROOT/'verification/results'/f'timestepping_{a.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    output.mkdir(parents=True,exist_ok=True)
    cases=['ignition','flame'] if a.case=='both' else [a.case]
    config={k:v for k,v in vars(a).items() if k not in ['output','resume','analyze_only']}
    config={k:str(v) if isinstance(v,Path) or k=='dt_max' else v for k,v in config.items()}
    source_files=list((ROOT/'include').glob('*.h'))+list((ROOT/'source').glob('*.cc'))+[
        ROOT/'CMakeLists.txt',HERE.parent/'reference_suite/Benchmark.cc',Path(__file__),HERE/'analyze.py']
    hashes={str(f.relative_to(ROOT)):sha(f) for f in source_files}
    path=output/'manifest.json'
    if path.exists():
        if not a.resume:p.error('Output already has a campaign; use --resume or a fresh directory')
        manifest=read(path)
        if not compatible_resume(manifest,config,sha(binary),hashes):
            p.error('Resume requires identical numerical settings, binary and sources; reporting intervals may change')
        if manifest['configuration']!=config or manifest['source_sha256']!=hashes:
            manifest.setdefault('reporting_updates',[]).append(dict(
                previous_configuration=manifest['configuration'],previous_source_sha256=manifest['source_sha256']))
            manifest['configuration']=config;manifest['source_sha256']=hashes
            save(path,manifest)
    else:
        manifest=dict(configuration=config,binary_sha256=sha(binary),source_sha256=hashes,runs={},
            note='Nodal conservative projection; Aswin quadrature-aware correction; GLL fluid; p+1 GL chemistry; full mass; HLLC/LF fallback and BR2. Strang order is two.')
        save(path,manifest)
    refs=output/'references';refs.mkdir(exist_ok=True)
    for case in cases:
        meta=check_data(a.data,case)
        for filename in set(meta['files'])|{case+'.json'}:
            src=a.data/filename;dest=refs/filename
            if dest.exists() and sha(dest)!=sha(src):p.error('Frozen reference changed: '+filename)
            if not dest.exists():shutil.copy2(src,dest)
        check_data(refs,case)
    if 'flame' in cases:
        pinned=ROOT/'verification/results/aswin_pelec_baseline_20261031_152952_788702/references'
        src=pinned/'pelec_profiles.npz';dest=refs/src.name
        if not src.is_file():p.error('The frozen PeleC reference is missing: '+str(src))
        for filename in ['LiDryer.yaml','flame_initial.csv']:
            if sha(refs/filename)!=sha(pinned/filename):p.error('Initial/mechanism differs from the pinned PeleC case')
        if dest.exists() and sha(dest)!=sha(src):p.error('PeleC reference changed')
        if not dest.exists():shutil.copy2(src,dest)
    failures=[]
    for case in cases:
        cells=a.ignition_cells if case=='ignition' else a.flame_cells
        ranks=a.ignition_ranks if case=='ignition' else a.flame_ranks
        end=a.ignition_time if case=='ignition' else a.flame_time
        for degree in degrees:
            for scheme in schemes:
                key=f'{case}_N{cells}_p{degree}_{scheme}'
                old=manifest['runs'].get(key,{})
                if a.resume and old.get('directory'):
                    status_file=output/old['directory']/'status.json'
                    if status_file.is_file():
                        status=read(status_file)
                        if status.get('completed') or (a.mode=='smoke' and status.get('smoke_only') and status.get('steps')==5):
                            old['status']='completed';save(path,manifest);print('SKIP COMPLETED',key,flush=True);continue
                directory=output/key;attempt=1
                while directory.exists():
                    attempt+=1;directory=output/f'{key}_attempt{attempt}'
                directory.mkdir()
                integrator,split=SCHEMES[scheme]
                command=['mpirun','--bind-to','none','-np',ranks,binary,'--case',case,
                    '--mechanism',refs/'LiDryer.yaml','--initial',refs/f'{case}_initial.csv',
                    '--output',directory,'--cells',cells,'--degree',degree,'--projection','nodal',
                    '--integrator',integrator,'--implicit-split',split,'--final-time',end,
                    '--cfl',a.cfl,'--dt-mode','fixed' if a.fixed_dt else 'adaptive',
                    '--fixed-dt',a.fixed_dt,'--dt-max',a.dt_max,
                    '--chemistry-quadrature','gauss','--chemistry-gauss-points',0,'--correction','aswin',
                    '--bdf-rtol',a.bdf_rtol,'--bdf-atol',a.bdf_atol,
                    '--bdf-step-statistics',int(a.bdf_step_statistics),
                    '--chemistry-estimator',a.chemistry_estimator,
                    '--history-dt',min(end/100,1e-6 if case=='ignition' else 1e-7),
                    '--progress-every',1 if a.mode=='smoke' else progress_stride(a,case)]
                if a.mode=='smoke':command+=['--smoke-steps',5]
                entry=dict(case=case,cells=cells,ranks=ranks,degree=degree,scheme=scheme,
                    directory=directory.name,status='running',command=list(map(str,command)))
                manifest['runs'][key]=entry;save(path,manifest)
                try:
                    launch(command,directory/'run.log',cwd=ROOT)
                    status=read(directory/'status.json')
                    if a.mode=='smoke' and status['steps']!=5:raise RuntimeError('Smoke must take five steps')
                    entry['status']='completed';entry['result']=status
                except Exception as error:
                    entry['status']='failed';entry['error']=str(error);failures.append(key)
                save(path,manifest)
    analyze_output(output)
    print('RESULTS',output,flush=True)
    if failures:raise SystemExit('FAILED: '+', '.join(failures))

if __name__=='__main__':main()
