#!/usr/bin/env python3
"""Pinned 32^3-element Q3 nonreacting campaign. Preparation never submits."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from hpc.pravega.scaling_suite import workflow as w


def assets():
    return json.loads((HERE/'campaign_manifest.json').read_text())


def load_case(dofs,degree,name,end_star=20.):
    if (dofs,degree,end_star)!=(128,3,20.):
        raise ValueError('This pinned campaign requires 128^3 DOFs, p=3 and t*=20')
    entry=assets()['cases'][name]
    path=ROOT/entry['input']
    if w.sha(path)!=entry['input_sha256']:raise ValueError('Pinned PRM changed: '+str(path))
    case=w.read_case(path);plan=copy.deepcopy(entry['plan'])
    if w.sha(ROOT/case['Physics']['mechanism'])!=plan['mechanism_sha256']:
        raise ValueError('Pinned mechanism changed')
    if case['Mesh']['cells']!='32,32,32' or case['Mesh']['degree']!='3':raise ValueError('Wrong mesh')
    if case['Physics']['reacting']!='false' or case['Time']['integrator']!='ssprk3':raise ValueError('Wrong physics/integrator')
    if not math.isclose(float(case['Time']['final time']),20*plan['flow_time_s'],rel_tol=1e-14):
        raise ValueError('Wrong convective endpoint')
    return case,plan


def checked_production(case,plan,folder,ranks,nodes,binary):
    """At the production rank count, check at most 1+10 steps, then start fresh."""
    preflight=folder.with_name(folder.name+'_preflight')
    preflight.mkdir(parents=True,exist_ok=False)
    probe=copy.deepcopy(case)
    probe['Time'].update(dt='0',**{'final time':format(plan['flow_time_s']*1e-12,'.17g'),
                                'max steps':'1','max retries':'0'})
    probe['Output'].update(**{'every steps':'1','history every steps':'1'})
    _,probe_rows=w.launch(probe,plan,preflight/'probe',ranks,nodes,binary,1)
    dt=w.probe_limit(probe_rows[-1],float(case['Time']['dt max']))
    timed=copy.deepcopy(case)
    timed['Time'].update(dt='0',**{'final time':format(8*dt,'.17g'),'max steps':'10','max retries':'0'})
    timed['Output'].update(**{'every steps':'1','history every steps':'1'})
    status,rows=w.launch(timed,plan,preflight/'timed',ranks,nodes,binary,10)
    if status['steps']<5:raise ValueError('Insufficient preflight steps')
    placement=w.placement((preflight/'timed/run.log').read_text(errors='replace'),nodes,ranks)
    cycle=statistics.median(rows[i]['wall_seconds']-rows[i-1]['wall_seconds'] for i in range(3,len(rows)-1))
    dt_star=statistics.median(row['dt_star'] for row in rows[3:-1])
    if not all(math.isfinite(x) and x>0 for x in (cycle,dt_star)):raise ValueError('Invalid preflight timing')
    estimate=20/dt_star*cycle
    w.save(preflight/'preflight.json',dict(passed=True,steps=status['steps'],placement=placement,
        cycle_seconds=cycle,initial_dt_star=dt_star,initial_rate_extrapolation_seconds=estimate,
        note='Startup estimate, not a guarantee of late-time stability or walltime.'))
    print('PREFLIGHT PASS {}: {:.4f} s/step, dt*={:.6g}; initial-rate t*=20 {:.2f} h'.format(
        plan['name'],cycle,dt_star,estimate/3600),flush=True)
    if estimate>.7*plan['allocation_seconds']:
        raise ValueError('Startup estimate consumes over 70% of allocation; do not start an unfittable trajectory')
    # production() creates its own folder and starts again from the original IC.
    w.production(case,plan,folder,ranks,nodes,binary)
    plot_status=folder/'plot_status.json'
    if plot_status.exists() and json.loads(plot_status.read_text()).get('completed'):return
    python=ROOT/'.venv-plots/bin/python'
    if python.is_file():
        env=os.environ.copy();env['MPLBACKEND']='Agg'
        with (folder/'plot_postprocess.log').open('w') as stream:
            result=subprocess.run([str(python),str(ROOT/'verification/tgv/analyze.py'),str(folder),
                                   '--plots-dir',str(folder/'plots')],cwd=str(ROOT),env=env,
                                  stdout=stream,stderr=subprocess.STDOUT)
        w.save(plot_status,dict(completed=result.returncode==0,python=str(python),returncode=result.returncode,
                               action='See plot_postprocess.log; completed solver histories remain valid'))


def prepare(args):
    root=args.output.resolve()
    if root.exists():raise ValueError('Prepared directory exists; use it or choose another --output')
    manifest=assets();prefix=w.dependency_prefix(args.template)
    partition=args.partition or w.queue_for(args.ranks)
    hours,minutes,seconds=map(int,args.walltime.split(':'))
    allocation=hours*3600+minutes*60+seconds
    suite=dict(version=1,degrees=[3],cases=list(manifest['cases']),jobs=[],
               campaign_manifest_sha256=w.sha(HERE/'campaign_manifest.json'))
    for name in manifest['cases']:
        load_case(128,3,name)
        directory=root/'jobs'/name
        spec=dict(mode='production',dofs=128,degrees=[3],cases=[name],ranks=args.ranks,
                  partition=partition,walltime=args.walltime,end_star=20.,allocation_seconds=allocation,
                  job_name='tgv128p3_'+('lf' if name=='low_mach_lf' else 'comp200_ching'),
                  campaign_manifest_sha256=suite['campaign_manifest_sha256'],bounded_preflight=True)
        w.write_job(directory,spec,prefix,executor=Path(__file__).resolve())
        suite['jobs'].append(dict(folder=str(directory),dofs=128,ranks=args.ranks,partition=partition,
                                 nodes=args.ranks//48,case=name,walltime=args.walltime))
    w.save(root/'suite.json',suite)
    print('Prepared two independent jobs; none submitted. Each includes bounded preflight then t*=20.')
    for job in suite['jobs']:print('{}: {} nodes, {} ranks, {}, {}'.format(
        job['case'],job['nodes'],job['ranks'],job['partition'],job['walltime']))


def execute(args):
    spec=json.loads(args.spec.read_text())
    if spec['campaign_manifest_sha256']!=w.sha(HERE/'campaign_manifest.json'):
        raise ValueError('Campaign manifest changed after job preparation')
    def loader(*values):
        case,plan=load_case(*values);plan['allocation_seconds']=spec['allocation_seconds']
        return case,plan
    return w.execute(args,case_loader=loader,production_runner=checked_production)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command');sub.required=True
    p=sub.add_parser('prepare');p.add_argument('--output',type=Path,default=HERE/'prepared')
    p.add_argument('--ranks',type=int,default=1536)
    p.add_argument('--partition',choices=('small','medium'))
    p.add_argument('--walltime',default='08:00:00')
    p.add_argument('--template',type=Path,default=ROOT/'hpc/pravega/calibration/jobscript')
    p=sub.add_parser('submit');p.add_argument('--folder',type=Path,default=HERE/'prepared')
    p=sub.add_parser('execute');p.add_argument('--spec',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='prepare':prepare(args)
    elif args.command=='submit':args.dofs=128;w.submit(args)
    else:return execute(args)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError,subprocess.SubprocessError) as error:
        print('ERROR: '+str(error),file=sys.stderr);raise SystemExit(1)
