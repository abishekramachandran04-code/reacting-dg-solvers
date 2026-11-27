#!/usr/bin/env python3
"""Prepare/run bounded Pravega scaling jobs and explicit production inputs.

Python 3.6+, standard library only. Preparation never submits jobs. Execution
requires a Slurm allocation. No solver or numerical-method source is modified.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'verification/reference_suite'))
from common import read_case, write_case

CASES=('low_mach_lf','low_mach_hllc','compressible_hllc','reacting_aswin','reacting_ching')
RANK_PLAN={64:(96,192,384,768),128:(192,384,768,1536),256:(384,768,1536,3072)}
WALLTIME={64:'00:30:00',128:'01:00:00',256:'03:00:00'}
FLUID={1:3,2:4,3:6}


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def clean(value):
    if isinstance(value,float) and not math.isfinite(value): return None
    if isinstance(value,dict): return {key:clean(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)): return [clean(item) for item in value]
    return value


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_case(dofs,degree,name,end_star=20.):
    if degree not in FLUID or name not in CASES: raise ValueError('Unknown degree or case')
    if not math.isfinite(end_star) or end_star<=0:raise ValueError('End time must be positive and finite')
    calibration=json.loads((ROOT/'hpc/pravega/calibration/calibration_manifest.json').read_text())
    plan=dict(next(item for item in calibration['runs'] if item['name']==name))
    references=json.loads((ROOT/'verification/tgv/manifest.json').read_text())
    reference=next(item for item in references['cases'] if item['family']==plan['family']
        and item['flux']==plan['flux'] and item['cells_per_axis']==32)
    case=read_case(ROOT/'hpc/pravega/calibration'/(name+'.prm'))
    n=int(math.floor(dofs/float(degree+1)+.5))
    case['Mesh'].update(cells=','.join([str(n)]*3),degree=str(degree))
    case['Numerics'].update(**{'fluid gauss points':str(FLUID[degree]),
                               'chemistry gauss points':str(degree+1)})
    case['Time'].update(dt='0',**{'final time':format(end_star*plan['flow_time_s'],'.17g'),
        'max steps':'10','max retries':'0'})
    case['Output'].update(directory='__OUTPUT_DIRECTORY__',snapshots='false',**{
        'csv snapshots':'false','every steps':'10','history every steps':'1'})
    plan.update(name=name,family=plan['family'],cells_per_axis=n,degree=degree,
        target_dofs_per_axis=dofs,actual_dofs_per_axis=n*(degree+1),
        scalar_dofs=(n*(degree+1))**3,property_model='cantera',
        viscous_gradients='conservative_chain_rule',integrator='ssprk3',
        fluid_quadrature='gauss',fluid_gauss_points_per_direction=FLUID[degree],
        chemistry_gauss_points_per_direction=degree+1,end_time_star=end_star,
        final_time_s=end_star*plan['flow_time_s'],reference_mach=reference['mach_reference'],
        reference_reynolds=reference['reynolds_reference'],components=reference['components'])
    return case,plan


def queue_for(ranks):
    if ranks<96 or ranks%48: raise ValueError('Active ranks must be a multiple of 48 and at least 96')
    if ranks<=1056:return 'small'
    if 1104<=ranks<=8160:return 'medium'
    raise ValueError('Rank count outside the prepared small/medium policy')


def dependency_prefix(template):
    lines=Path(template).read_text().splitlines()
    marker='# Prepend the same working two-node debug dependency prefix'
    positions=[i for i,line in enumerate(lines) if line.startswith(marker)]
    if len(positions)!=1: raise ValueError('Working calibration jobscript marker missing or ambiguous')
    prefix=lines[:positions[0]]
    for flag in ('--nodes=2','--ntasks-per-node=48','--partition=debug'):
        if not any(line.startswith('#SBATCH') and flag in line for line in prefix):
            raise ValueError('Unexpected dependency-template allocation: '+flag)
    return prefix


def write_job(folder,spec,prefix,executor=None):
    folder=Path(folder)
    ranks=spec['ranks'];partition=spec['partition']
    if partition not in ('debug','small','small72','medium'):raise ValueError('Unsupported partition')
    if ranks<96 or ranks%48:raise ValueError('Ranks must be a multiple of 48 and at least 96')
    if partition=='debug' and ranks>528:raise ValueError('Debug permits at most 528 ranks')
    if partition=='medium' and not 1104<=ranks<=8160:raise ValueError('Invalid medium allocation')
    if partition in ('small','small72') and not 96<=ranks<=1056:raise ValueError('Invalid small allocation')
    match=re.fullmatch(r'(\d+):(\d{2}):(\d{2})',spec['walltime'])
    if not match:raise ValueError('Use walltime HH:MM:SS')
    hours,minutes,seconds=map(int,match.groups())
    maximum=1 if partition=='debug' else 72 if partition=='small72' else 24
    duration=hours*3600+minutes*60+seconds
    if minutes>=60 or seconds>=60 or not 0<duration<=maximum*3600:
        raise ValueError('Walltime exceeds partition policy')
    label=spec.get('job_name','tg{}-d{}-r{}'.format('s' if spec['mode']=='scale' else 'p',spec['dofs'],ranks))
    if not re.fullmatch(r'[A-Za-z0-9_-]+',label):raise ValueError('Invalid job name')
    lines=[]
    for line in prefix:
        if line.startswith('#SBATCH'):
            line=re.sub(r'--nodes=\d+','--nodes='+str(ranks//48),line)
            line=re.sub(r'--partition=\S+','--partition='+partition,line)
            line=re.sub(r'--time=\S+','--time='+spec['walltime'],line)
            line=re.sub(r'--job-name=\S+','--job-name='+label,line)
        lines.append(line)
    lines+=['set -eu','export OMP_NUM_THREADS=1','export OPENBLAS_NUM_THREADS=1',
            'export MKL_NUM_THREADS=1','export DEAL_II_NUM_THREADS=1',
            'export I_MPI_JOB_RESPECT_PROCESS_PLACEMENT=off','export I_MPI_PIN=on',
            'export I_MPI_PIN_CELL=core','export I_MPI_PIN_DOMAIN=core',
            'export I_MPI_PIN_ORDER=scatter','export I_MPI_PIN_RESPECT_CPUSET=on',
            'export I_MPI_DEBUG=4','cd '+shlex.quote(str(ROOT)),
            'python3 '+shlex.quote(str(executor or HERE/'workflow.py'))+' execute --spec '+
                shlex.quote(str((folder/'spec.json').resolve()))]
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'jobscript').write_text('\n'.join(lines)+'\n')
    save(folder/'spec.json',spec)


def prepare(args):
    output=args.output.resolve()
    if output.exists():raise ValueError('Prepared directory exists; use it or choose another --output')
    if len(set(args.dofs))!=len(args.dofs) or len(set(args.degrees))!=len(args.degrees):
        raise ValueError('Repeated DOF targets or degrees')
    if args.ranks and len(set(args.ranks))!=len(args.ranks):raise ValueError('Repeated rank counts')
    cases=list(getattr(args,'cases',CASES))
    if not cases or len(set(cases))!=len(cases) or any(name not in CASES for name in cases):
        raise ValueError('Select distinct known cases')
    prefix=dependency_prefix(args.template)
    manifest=dict(version=1,mode='scale',dofs=args.dofs,degrees=args.degrees,cases=cases,jobs=[],
        policy='One one-step probe plus an eight-initial-step horizon per case; hard main cap ten, zero retries',
        references=json.loads((ROOT/'verification/tgv/references.json').read_text()))
    for dofs in args.dofs:
        for ranks in (args.ranks or RANK_PLAN[dofs]):
            partition=getattr(args,'partition',None) or queue_for(ranks)
            folder=output/'jobs'/('d{}_r{}'.format(dofs,ranks))
            spec=dict(mode='scale',dofs=dofs,degrees=args.degrees,cases=cases,ranks=ranks,
                      partition=partition,walltime=getattr(args,'walltime',None) or WALLTIME[dofs])
            write_job(folder,spec,prefix)
            manifest['jobs'].append(dict(dofs=dofs,ranks=ranks,folder=str(folder.resolve()),
                partition=partition,nodes=ranks//48,walltime=spec['walltime']))
    save(output/'suite.json',manifest)
    print('Prepared {} scaling jobs; none submitted.'.format(len(manifest['jobs'])))
    for dofs in args.dofs:
        print('Target {}^3 DOFs: {}'.format(dofs,', '.join('p{}: {}^3 actual'.format(
            p,get_case(dofs,p,cases[0])[1]['actual_dofs_per_axis']) for p in args.degrees)))
    for job in manifest['jobs']:
        print('d{} r{}: {} nodes, {}, {}'.format(job['dofs'],job['ranks'],job['nodes'],job['partition'],job['walltime']))


def submit(args):
    root=args.folder.resolve();manifest=json.loads((root/'suite.json').read_text())
    jobs=[job for job in manifest['jobs'] if job['dofs']==args.dofs]
    if not jobs:raise ValueError('No jobs for that DOF target')
    for job in jobs:
        directory=Path(job['folder'])
        if (directory/'submission.json').exists():
            print('Already submitted: '+str(directory));continue
        subprocess.run(['bash','-n',str(directory/'jobscript')],check=True)
        result=subprocess.check_output(['sbatch','--parsable','--chdir',str(directory),
                                        str(directory/'jobscript')],universal_newlines=True).strip()
        job_id=result.split(';')[0]
        if not job_id.isdigit():raise ValueError('Unexpected sbatch response: '+result)
        save(directory/'submission.json',dict(job_id=job_id,submitted_utc=datetime.now(timezone.utc).isoformat(),
              results=str(ROOT/'results'/('pravega_scale_'+job_id))))
        print('Submitted job {}: d{} r{}, {}'.format(job_id,job['dofs'],job['ranks'],job['partition']),flush=True)


def history(folder):
    with (folder/'history.csv').open(newline='') as stream:
        return [{key:float(value) for key,value in row.items()} for row in csv.DictReader(stream)]


def placement(log,nodes,ranks):
    records={}
    for line in log.splitlines():
        line=line.split('MPI startup():',1)[-1].strip()
        match=re.match(r'^(\d+)\s+\d+\s+(\S+)\s+(\{[\d, -]+\}|\d+)\s*$',line)
        if not match or match.group(2) not in nodes:continue
        mask=set()
        for item in re.split(r'[,\s]+',match.group(3).strip('{} ')):
            if not item:continue
            if '-' in item:
                lo,hi=map(int,item.split('-'));mask.update(range(lo,hi+1))
            else:mask.add(int(item))
        records[int(match.group(1))]=(match.group(2),mask)
    if set(records)!=set(range(ranks)):raise ValueError('MPI pinning table incomplete or unrecognized')
    counts=Counter(node for node,mask in records.values())
    if dict(counts)!={node:48 for node in nodes}:raise ValueError('MPI host distribution differs from 48/node')
    used={node:set() for node in nodes}
    for node,mask in records.values():
        if not mask or used[node]&mask:raise ValueError('Overlapping or empty CPU pinning masks')
        used[node].update(mask)
    return dict(verified=True,ranks_per_host=dict(counts))


def launch(case,plan,folder,ranks,nodes,binary,maximum):
    folder.mkdir(parents=True,exist_ok=False)
    case['Output']['directory']=str(folder)
    write_case(folder/'input.prm',case)
    command=['mpirun','-np',str(ranks),'-ppn','48','-hosts',','.join(nodes),str(binary),str(folder/'input.prm')]
    save(folder/'launch.json',dict(command=command,binary_sha256=sha(binary),
        input_sha256=sha(folder/'input.prm'),active_ranks=ranks))
    setup=dict(plan,actual_parameters=case,references=json.loads((ROOT/'verification/tgv/references.json').read_text()),
        mechanism_sha256=sha(ROOT/case['Physics']['mechanism']))
    setup['final_time_s']=float(case['Time']['final time'])
    setup['end_time_star']=setup['final_time_s']/plan['flow_time_s']
    save(folder/'tgv_setup.json',setup)
    with (folder/'run.log').open('w') as stream:
        result=subprocess.run(command,cwd=str(ROOT),stdout=stream,stderr=subprocess.STDOUT)
    (folder/'exit_code.txt').write_text(str(result.returncode)+'\n')
    if not (folder/'status.json').exists():raise ValueError('Solver did not write status.json: '+str(folder))
    status=json.loads((folder/'status.json').read_text())
    expected=float(case['Time']['final time'])
    if (result.returncode!=0 or not status['completed'] or status['error'] or status['mpi_ranks']!=ranks
        or not 1<=status['steps']<=maximum or status['rejected_steps']!=0
        or not math.isclose(status['time'],expected,rel_tol=1e-12,abs_tol=1e-30)):
        raise ValueError('Run did not complete normally: '+str(folder)+'; '+str(status)+'; MPI exit '+str(result.returncode))
    hist=history(folder)
    if len(hist)!=status['steps']+1:raise ValueError('Expected history every accepted step')
    for row in hist:
        if not all(math.isfinite(row[key]) for key in ('time','T_min','T_max','integral_rho','integral_rhoE')):
            raise ValueError('Nonfinite physical history')
    return status,hist


def probe_limit(row,cap):
    for key in ('dt_advection','dt_diffusion','dt_combined'):
        if not math.isfinite(row[key]) or row[key]<=0:raise ValueError('Invalid initial adaptive '+key)
    if not math.isfinite(cap) or cap<=0:raise ValueError('Invalid user timestep cap')
    return min(row['dt_combined'],cap)


def execute(args,case_loader=None,production_runner=None):
    spec=json.loads(args.spec.read_text())
    job_id=os.environ.get('SLURM_JOB_ID')
    if not job_id or int(os.environ.get('SLURM_NTASKS','0'))!=spec['ranks']:
        raise ValueError('Execute requires its matching Slurm allocation')
    nodes=subprocess.check_output(['scontrol','show','hostnames',os.environ['SLURM_JOB_NODELIST']],
                                  universal_newlines=True).splitlines()
    if len(nodes)*48!=spec['ranks']:raise ValueError('Expected 48 allocated cores per node')
    prefix='pravega_scale_' if spec['mode']=='scale' else 'pravega_production_'
    output=ROOT/'results'/(prefix+job_id)
    output.mkdir(parents=True,exist_ok=False)
    save(output/'spec.json',spec)
    (output/'allocated_hosts.txt').write_text('\n'.join(nodes)+'\n')
    binary=ROOT/'build-pravega-mpi/reactive_euler_3d'
    save(output/'environment.json',dict(binary_sha256=sha(binary),allocated_ranks=spec['ranks'],
        nodes=nodes,pinning={key:value for key,value in os.environ.items() if key.startswith('I_MPI_PIN')},
        time_utc=datetime.now(timezone.utc).isoformat()))
    records=[];errors=[]
    for degree in spec['degrees']:
        for name in spec['cases']:
            case,plan=(case_loader or get_case)(spec['dofs'],degree,name,spec.get('end_star',20.))
            case_id='d{}_p{}_{}'.format(spec['dofs'],degree,name)
            folder=output/case_id
            print('Starting {} on {} ranks'.format(case_id,spec['ranks']),flush=True)
            try:
                if spec['mode']=='production':
                    case['Time'].update(**{'max steps':'100000000','max retries':'14'})
                    case['Output'].update(**{'every steps':'100','history every steps':'20'})
                    # Production cadence/retries are validated separately from the bounded runner.
                    (production_runner or production)(case,plan,folder,spec['ranks'],nodes,binary)
                    records.append(dict(case_id=case_id,production=True,folder=str(folder),passed=True))
                else:
                    probe_case=json.loads(json.dumps(case))
                    probe_case['Time'].update(**{'final time':format(plan['flow_time_s']*1e-12,'.17g'),
                                                'max steps':'1'})
                    _,probe=launch(probe_case,plan,folder/'probe',spec['ranks'],nodes,binary,1)
                    dt=probe_limit(probe[-1],float(case['Time']['dt max']))
                    # A normal finite horizon avoids the earlier intentional nonzero MPI exit.
                    case['Time']['final time']=format(8*dt,'.17g')
                    status,hist=launch(case,plan,folder/'timed',spec['ranks'],nodes,binary,10)
                    if status['steps']<5:raise ValueError('Too few steps for a warm timing sample')
                    warm=hist[3:-1]
                    cycles=[hist[i]['wall_seconds']-hist[i-1]['wall_seconds'] for i in range(3,len(hist)-1)]
                    if not warm or not all(math.isfinite(value) and value>0 for value in cycles):
                        raise ValueError('Invalid warm timing sample')
                    for row in warm:
                        if not math.isfinite(row['dt_star']) or row['dt_star']<=0:
                            raise ValueError('Invalid convective timestep')
                        if any(row[key]!=0 for key in ('newton_iterations','gmres_iterations',
                                                       'jacobian_products','preconditioner_builds')):
                            raise ValueError('Unexpected implicit work in SSPRK3')
                    pinning=placement((folder/'timed/run.log').read_text(errors='replace'),nodes,spec['ranks'])
                    records.append(dict(case_id=case_id,dofs=spec['dofs'],actual_dofs=plan['actual_dofs_per_axis'],
                        degree=degree,case=name,ranks=spec['ranks'],steps=status['steps'],passed=True,
                        folder=str(folder/'timed'),initial_dt=dt,
                        cycle_seconds=statistics.median(cycles),rk_seconds=statistics.median(row['step_seconds'] for row in warm),
                        dt_star=statistics.median(row['dt_star'] for row in warm),placement=pinning,
                        final={key:value for key,value in hist[-1].items() if key in ('time','T_min','T_max','integral_rho','integral_rhoE')
                               or key.startswith('integral_rhoY_')}))
                    print('PASS {} r{}: {:.5f} s/step, dt*={:.6g}, {} steps'.format(
                        case_id,spec['ranks'],records[-1]['cycle_seconds'],records[-1]['dt_star'],status['steps']),flush=True)
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                errors.append(case_id+': '+str(error))
                print('FAIL '+errors[-1],flush=True)
                for path in sorted(folder.rglob('run.log')):
                    print(str(path)+'\n'+'\n'.join(path.read_text(errors='replace').splitlines()[-25:]),flush=True)
            save(output/'summary.json',dict(spec=spec,records=records,errors=errors,finished=False))
    save(output/'summary.json',dict(spec=spec,records=records,errors=errors,finished=True))
    print('SCALING/PRODUCTION JOB FINISHED: {} failed cases; {}'.format(len(errors),output),flush=True)
    return bool(errors)


def production(case,plan,folder,ranks,nodes,binary):
    """Full user-launched trajectory; never called by prepare/scale commands."""
    folder.mkdir(parents=True,exist_ok=False)
    case['Output']['directory']=str(folder)
    write_case(folder/'input.prm',case)
    save(folder/'tgv_setup.json',dict(plan,actual_parameters=case,
        references=json.loads((ROOT/'verification/tgv/references.json').read_text()),
        mechanism_sha256=sha(ROOT/case['Physics']['mechanism'])))
    command=['mpirun','-np',str(ranks),'-ppn','48','-hosts',','.join(nodes),str(binary),str(folder/'input.prm')]
    save(folder/'launch.json',dict(command=command,binary_sha256=sha(binary),input_sha256=sha(folder/'input.prm')))
    with (folder/'run.log').open('w') as stream:
        result=subprocess.run(command,cwd=str(ROOT),stdout=stream,stderr=subprocess.STDOUT)
    status=json.loads((folder/'status.json').read_text())
    if result.returncode or not status['completed'] or not math.isclose(status['time'],float(case['Time']['final time']),rel_tol=1e-12):
        raise ValueError('Production run incomplete: '+str(status))
    try:
        sys.path.insert(0,str(ROOT))
        from verification.tgv.plots import load_record,plot_records
        plot_records([load_record(folder)],folder/'plots')
        save(folder/'plot_status.json',dict(completed=True))
    except ImportError as error:
        save(folder/'plot_status.json',dict(completed=False,reason=str(error),
            action='Postprocess saved histories using Python with numpy and matplotlib'))
        print('Plots pending: '+str(error),flush=True)


def collect(args):
    suite=json.loads((args.folder/'suite.json').read_text())
    records=[];errors=[];pending=[]
    for job in suite['jobs']:
        directory=Path(job['folder'])
        if not (directory/'submission.json').exists():
            pending.append(directory.name+': not submitted');continue
        submission=json.loads((directory/'submission.json').read_text())
        summary_path=Path(submission['results'])/'summary.json'
        if not summary_path.exists():pending.append(directory.name+': no summary yet');continue
        summary=json.loads(summary_path.read_text())
        records.extend(summary['records']);errors.extend(summary['errors'])
        expected=len(suite['degrees'])*len(suite.get('cases',CASES))
        if not summary.get('finished',False) or len(summary['records'])+len(summary['errors'])<expected:
            pending.append(directory.name+': unfinished; check Slurm state')
    groups={}
    for record in records:
        groups.setdefault(record['case_id'],[]).append(record)
    best=[]
    for case_id,items in sorted(groups.items()):
        items.sort(key=lambda item:item['ranks'])
        baseline=items[0]
        for item in items:
            difference=max(abs(item['final'][key]-baseline['final'][key])/
                max(abs(item['final'][key]),abs(baseline['final'][key]),1e-300)
                for key in baseline['final'])
            if difference>1e-8:errors.append(case_id+' r'+str(item['ranks'])+': rank-dependent final observables '+str(difference))
            item['observable_relative_difference']=difference
            item['speedup_vs_smallest_tested']=baseline['cycle_seconds']/item['cycle_seconds']
        winner=min(items,key=lambda item:item['cycle_seconds'])
        best.append(winner)
        print('{}: {}'.format(case_id,'; '.join('r{} {:.4f}s'.format(item['ranks'],item['cycle_seconds']) for item in items)))
        print('  Lowest measured: r{}; initial-rate t*=20 extrapolation {:.1f} h'.format(
            winner['ranks'],20/winner['dt_star']*winner['cycle_seconds']/3600))
    save(args.folder/'scaling_summary.json',dict(records=records,lowest_measured=best,errors=errors,pending=pending,
        note='Initial short samples; production cost and stability may change. Best means fastest measured, not proven optimal.'))
    if records:
        fields=('case_id','dofs','actual_dofs','degree','case','ranks','steps','cycle_seconds','rk_seconds','dt_star','observable_relative_difference')
        with (args.folder/'scaling_summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for record in records:writer.writerow({key:record.get(key,'') for key in fields})
    for item in pending:print('PENDING '+item)
    for item in errors:print('CHECK '+item)
    return bool(errors)


def prepare_production(args):
    measured=json.loads(args.measurements.read_text())
    case_id='d{}_p{}_{}'.format(args.dofs,args.degree,args.case)
    candidates=[item for item in measured['records'] if item['case_id']==case_id and item['ranks']==args.ranks]
    if not candidates or any(error.startswith(case_id+' ') for error in measured['errors']):
        raise ValueError('Collect successful scaling results for this case and rank count first')
    case,plan=get_case(args.dofs,args.degree,args.case,args.end_star)
    partition=args.partition or queue_for(args.ranks)
    spec=dict(mode='production',dofs=args.dofs,degrees=[args.degree],cases=[args.case],ranks=args.ranks,
              partition=partition,walltime=args.walltime,end_star=args.end_star,measured_scaling=candidates[0])
    write_job(args.output.resolve(),spec,dependency_prefix(args.template))
    print('Prepared full production job; not submitted: '+str(args.output.resolve()))
    measured=candidates[0]
    print('Initial-rate horizon extrapolation: {:.1f} hours; not a production ETA.'.format(
        args.end_star/measured['dt_star']*measured['cycle_seconds']/3600))
    print('No checkpoint/restart is implemented; choose a walltime and horizon that fit the queue.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command');sub.required=True
    prep=sub.add_parser('prepare')
    prep.add_argument('--output',type=Path,default=HERE/'prepared')
    prep.add_argument('--template',type=Path,default=ROOT/'hpc/pravega/calibration/jobscript')
    prep.add_argument('--dofs',type=int,nargs='+',choices=(64,128,256),default=[64,128,256])
    prep.add_argument('--degrees',type=int,nargs='+',choices=(1,2,3),default=[1,2,3])
    prep.add_argument('--ranks',type=int,nargs='+')
    prep.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    prep.add_argument('--partition',choices=('debug','small','small72','medium'))
    prep.add_argument('--walltime',help='Override the scaling allocation limit (HH:MM:SS)')
    send=sub.add_parser('submit');send.add_argument('--folder',type=Path,default=HERE/'prepared')
    send.add_argument('--dofs',type=int,choices=(64,128,256),required=True)
    run=sub.add_parser('execute');run.add_argument('--spec',type=Path,required=True)
    collect_parser=sub.add_parser('collect');collect_parser.add_argument('--folder',type=Path,default=HERE/'prepared')
    prod=sub.add_parser('production')
    prod.add_argument('--output',type=Path,required=True)
    prod.add_argument('--template',type=Path,default=ROOT/'hpc/pravega/calibration/jobscript')
    prod.add_argument('--dofs',type=int,choices=(64,128,256),required=True)
    prod.add_argument('--degree',type=int,choices=(1,2,3),required=True)
    prod.add_argument('--case',choices=CASES,required=True)
    prod.add_argument('--ranks',type=int,required=True)
    prod.add_argument('--partition',choices=('debug','small','small72','medium'))
    prod.add_argument('--walltime',required=True)
    prod.add_argument('--end-star',type=float,default=20.)
    prod.add_argument('--measurements',type=Path,default=HERE/'prepared/scaling_summary.json')
    args=parser.parse_args()
    if args.command=='prepare':prepare(args)
    elif args.command=='submit':submit(args)
    elif args.command=='execute':return execute(args)
    elif args.command=='collect':return collect(args)
    else:prepare_production(args)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        print('ERROR: '+str(error),file=sys.stderr);raise SystemExit(1)
