#!/usr/bin/env python3
"""User-run diagnosis matrix: both cases, p=0/1/2/3, L2 and nodal projection."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]/'reference_suite'))
from common import ROOT,HERE as REFERENCES,check_data,launch,read,save,sha

def matrix(cases,degrees,projections):
    return [(case,p,projection) for case in cases for p in degrees for projection in projections]

def completed_on_disk(directory,mode,end):
    path=directory/'status.json'
    if not path.is_file():return False
    state=read(path)
    if not state.get('completed') or not (directory/'final.csv').is_file():return False
    return state.get('steps')==5 if mode=='smoke' else abs(state.get('time_s',-1)-end)<=max(1e-15,end*1e-12)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['both','ignition','flame'],default='both')
    parser.add_argument('--mode',choices=['smoke','full'],default='full')
    parser.add_argument('--ranks',type=int,default=4)
    parser.add_argument('--degrees',default='0,1,2,3')
    parser.add_argument('--projections',default='l2,nodal')
    parser.add_argument('--ignition-cells',type=int,default=8)
    parser.add_argument('--flame-cells',type=int,default=1024)
    parser.add_argument('--ignition-time',type=float,default=2e-4)
    parser.add_argument('--flame-time',type=float,default=1e-5)
    parser.add_argument('--flame-dt',type=float,default=1e-10,
                        help='0 selects the existing adaptive minimum; positive values select a fixed timestep')
    parser.add_argument('--ignition-dt',type=float,default=0.,help='0 selects the existing adaptive minimum')
    parser.add_argument('--chemistry-quadrature',choices=['gll','gauss'],default='gauss',
                        help='Source quadrature used in actual RK evolution, not only the frozen-state probe')
    parser.add_argument('--chemistry-gauss-points',type=int,default=0,
                        help='0 selects p+1 Gauss points, polynomial-exact for a linear source times a degree-p test function')
    parser.add_argument('--correction',choices=['aswin','aswin_nodal'],default='aswin',
                        help='aswin protects chemistry/fluid points; aswin_nodal retains the original support-node-only policy')
    parser.add_argument('--fluid-quadrature',choices=['current','gauss'],default='current',
                        help='Advection/diffusion volume rule only; chemistry and initial projection are independent')
    parser.add_argument('--fluid-gauss-points',type=int,default=0,
                        help='0 selects 2*p+4 Gauss points when --fluid-quadrature gauss is selected')
    parser.add_argument('--frozen-fluid-probe',action='store_true',
                        help='Save the initial nodal advection/diffusion/chemistry RHS for a controlled quadrature comparison')
    parser.add_argument('--momentum-diagnostics',action='store_true',
                        help='Flame/nodal only: accumulate every RK momentum contribution and save compact force budgets')
    parser.add_argument('--diagnostic-every-ignition',type=int,default=100)
    parser.add_argument('--diagnostic-every-flame',type=int,default=1000)
    parser.add_argument('--build',type=Path,default=ROOT/'build-cantera')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv)
    degrees=[int(p) for p in args.degrees.split(',')]
    projections=args.projections.split(',')
    if not degrees or any(p not in [0,1,2,3] for p in degrees) or any(p not in ['l2','nodal'] for p in projections):parser.error('Use degrees 0,1,2,3 and projections l2,nodal')
    if args.momentum_diagnostics and (args.case!='flame' or projections!=['nodal']):
        parser.error('Momentum campaign requires --case flame --projections nodal')
    if args.ranks<1 or min(args.ignition_cells,args.flame_cells)<args.ranks:parser.error('At least one cell per rank is required')
    if min(args.ignition_time,args.flame_time)<=0 or min(args.ignition_dt,args.flame_dt)<0:
        parser.error('Times must be positive; timestep 0 selects adaptive mode')
    if min(args.diagnostic_every_ignition,args.diagnostic_every_flame)<1:parser.error('Diagnostic stride must be positive')
    if args.chemistry_gauss_points<0 or (args.chemistry_gauss_points and args.chemistry_gauss_points<max(degrees)+1):
        parser.error('Gauss points must be 0 (automatic) or at least max(degrees)+1')
    if args.fluid_gauss_points<0 or (args.fluid_gauss_points and args.fluid_gauss_points<max(degrees)+1):
        parser.error('Fluid Gauss points must be 0 (automatic) or at least max(degrees)+1')
    if args.ignition_time>2e-4:parser.error('Prepared ignition reference ends at 200 microseconds')
    binary=(args.build/'reactive_balance_diagnostics').resolve()
    if not binary.is_file():parser.error(f'Build reactive_balance_diagnostics first: {binary}')
    cases=['ignition','flame'] if args.case=='both' else [args.case]
    output=(args.output or ROOT/'verification/results'/f'balance_diagnostics_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    frozen=output/'references'
    if output.exists() and not args.resume:parser.error('Output exists; select a new path or --resume')
    output.mkdir(parents=True,exist_ok=True)
    if not frozen.exists():shutil.copytree(REFERENCES/'data',frozen)
    for case in cases:check_data(frozen,case)
    if args.momentum_diagnostics:
        reference=ROOT/'verification/results/aswin_pelec_baseline_20261031_152952_788702/references'
        for name in ['LiDryer.yaml','flame_initial.csv']:
            if sha(frozen/name)!=sha(reference/name):parser.error(f'PeleC setup differs: {name}')
        target=frozen/'pelec_profiles.npz'
        if not target.exists():shutil.copy2(reference/'pelec_profiles.npz',target)
        if sha(target)!=sha(reference/'pelec_profiles.npz'):parser.error('Frozen PeleC reference differs')
    manifest_path=output/'manifest.json'
    manifest=read(manifest_path) if manifest_path.exists() else dict(mode=args.mode,cases={},binary_sha256=sha(binary),
        chemistry_quadrature=args.chemistry_quadrature,chemistry_gauss_points=args.chemistry_gauss_points,
        correction=args.correction,
        fluid_quadrature=args.fluid_quadrature,fluid_gauss_points=args.fluid_gauss_points,
        frozen_fluid_probe=args.frozen_fluid_probe,
        momentum_diagnostics=args.momentum_diagnostics,
        note=f'Actual evolution uses HLLC/BR2/full mass/{args.correction} correction, {args.fluid_quadrature} fluid volume quadrature and {args.chemistry_quadrature} chemistry source quadrature. Stage 10/11 files compare original GLL with Gauss on frozen states.',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(__file__).with_name('Runner.cc'),Path(__file__).with_name('Diagnostics.cc'),Path(__file__).with_name('DiagnosticOperator.cc'),Path(__file__).with_name('MomentumDiagnostics.cc'),Path(__file__).with_name('MomentumDiagnostics.h'),ROOT/'include/DGOperator.h',ROOT/'include/Positivity.h',ROOT/'source/DGOperator.cc',ROOT/'source/ViscousDG.cc',ROOT/'source/SplitOperators.cc',ROOT/'source/ChemistryTimeStep.cc',ROOT/'source/Transport.cc',ROOT/'source/Physics.cc']})
    if manifest['mode']!=args.mode or manifest['binary_sha256']!=sha(binary):parser.error('Resume needs the same mode and binary')
    if manifest.get('momentum_diagnostics',False)!=args.momentum_diagnostics:parser.error('Resume needs the same momentum diagnostic mode')
    if manifest.get('correction','aswin')!=args.correction:parser.error('Resume needs the same correction policy')
    if (manifest.get('chemistry_quadrature','gll')!=args.chemistry_quadrature or
        manifest.get('chemistry_gauss_points',0)!=args.chemistry_gauss_points):parser.error('Resume needs the same chemistry quadrature and Gauss points')
    if (manifest.get('fluid_quadrature','current')!=args.fluid_quadrature or
        manifest.get('fluid_gauss_points',0)!=args.fluid_gauss_points or
        manifest.get('frozen_fluid_probe',False)!=args.frozen_fluid_probe):parser.error('Resume needs the same fluid quadrature and frozen-probe settings')
    failures=[]
    for case,p,projection in matrix(cases,degrees,projections):
        key=f'{case}_p{p}_{projection}'; directory=output/key
        cells=args.ignition_cells if case=='ignition' else args.flame_cells
        end=args.ignition_time if case=='ignition' else args.flame_time
        dt=args.ignition_dt if case=='ignition' else args.flame_dt
        previous=manifest['cases'].get(key)
        if args.resume and previous:
            old_command=previous['command']
            expected={'--cells':str(cells),'--degree':str(p),'--projection':projection,
                      '--final-time':str(end),'--fixed-dt':str(dt),'-np':str(args.ranks),
                      '--chemistry-quadrature':args.chemistry_quadrature,'--chemistry-gauss-points':str(args.chemistry_gauss_points),
                      '--correction':args.correction,
                      '--fluid-quadrature':args.fluid_quadrature,'--fluid-gauss-points':str(args.fluid_gauss_points),
                      '--frozen-fluid-probe':str(int(args.frozen_fluid_probe)),
                      '--momentum-diagnostics':str(int(args.momentum_diagnostics))}
            for flag,value in expected.items():
                old_value=old_command[old_command.index(flag)+1] if flag in old_command else {'--chemistry-quadrature':'gll','--chemistry-gauss-points':'0','--momentum-diagnostics':'0','--fluid-quadrature':'current','--fluid-gauss-points':'0','--frozen-fluid-probe':'0','--correction':'aswin'}.get(flag)
                same=float(old_value)==float(value) if flag in ['--final-time','--fixed-dt'] else old_value==value
                if not same:parser.error(f'Resume options differ for {key}: {flag}')
            old_directory=output/previous.get('directory',key)
            if completed_on_disk(old_directory,args.mode,end):
                previous['status']='completed';previous['recovered_from_status']=True
                save(manifest_path,manifest)
                print('SKIP COMPLETED',key,flush=True)
                continue
            directory=old_directory
        if directory.exists():
            attempt=2
            while (output/f'{key}_attempt{attempt}').exists():attempt+=1
            directory=output/f'{key}_attempt{attempt}'
        directory.mkdir()
        command=['mpirun','--bind-to','none','-np',args.ranks,binary,'--case',case,
            '--mechanism',frozen/'LiDryer.yaml','--initial',frozen/f'{case}_initial.csv',
            '--output',directory,'--cells',cells,'--degree',p,'--projection',projection,
            '--final-time',end,'--fixed-dt',dt,'--diagnostic-every',
            args.diagnostic_every_ignition if case=='ignition' else args.diagnostic_every_flame,
            '--chemistry-quadrature',args.chemistry_quadrature,'--chemistry-gauss-points',args.chemistry_gauss_points,
            '--correction',args.correction,
            '--fluid-quadrature',args.fluid_quadrature,'--fluid-gauss-points',args.fluid_gauss_points,
            '--frozen-fluid-probe',int(args.frozen_fluid_probe),
            '--momentum-diagnostics',int(args.momentum_diagnostics),
            '--smoke-steps',5 if args.mode=='smoke' else 0]
        manifest['cases'][key]=dict(case=case,degree=p,projection=projection,cells=cells,directory=directory.name,
            chemistry_quadrature=args.chemistry_quadrature,chemistry_gauss_points=args.chemistry_gauss_points or p+1,
            correction=args.correction,
            fluid_quadrature=args.fluid_quadrature,
            fluid_points=(args.fluid_gauss_points or 2*p+4) if args.fluid_quadrature=='gauss' else max(2,p+1),
            command=list(map(str,command)),status='running')
        save(manifest_path,manifest)
        try:
            launch(command,directory/'run.log')
            status=read(directory/'status.json')
            if not status['completed'] or (args.mode=='smoke' and status['steps']!=5):raise RuntimeError('Diagnostic did not complete its requested run')
            manifest['cases'][key]['status']='completed'
            print('CASE COMPLETE',key,'steps=',status['steps'],'wall_s=',status['wall_s'],flush=True)
        except Exception as exc:
            manifest['cases'][key]['status']='failed';manifest['cases'][key]['error']=str(exc);failures.append(key)
            print('FAILED',key,str(exc),flush=True)
        # Keep snapshots directly. Per-file gzip on /mnt/e performs tens of
        # thousands of slow Windows filesystem operations between trajectories.
        # The reader accepts both these CSVs and legacy CSV.gz snapshots.
        save(manifest_path,manifest)
    if args.momentum_diagnostics:
        from momentum_analyze import analyze
    else:
        from analyze import analyze
    analyze(output)
    if args.momentum_diagnostics and args.mode=='full' and not failures:
        from plot_flame_pairs import main as plot_pairs
        plot_pairs([str(output),'--degrees',args.degrees])
    print('DIAGNOSIS RESULTS',output,flush=True)
    return int(bool(failures))

if __name__=='__main__':sys.exit(main())
