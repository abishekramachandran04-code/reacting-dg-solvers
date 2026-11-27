#!/usr/bin/env python3
"""Summarize bounded PARAM Pravega rank checks; Python 3.6+, standard library only."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import statistics

RANKS=(12,24,48,96)
CASES=('low_mach_lf','low_mach_hllc','compressible_hllc','reacting_aswin','reacting_ching')
CAP_ERROR='Maximum step count reached before final time'


def placement(log, ranks, nodes):
    """Parse Intel MPI 2019 I_MPI_DEBUG=4 rank/pid/node/CPU startup rows.

    Unknown output formats are reported as unverified rather than guessed.
    Logical CPU overlap is checked; the requested core-domain setting is also
    retained in the launch environment and logs for physical-core inspection.
    """
    records={}
    for line in log.splitlines():
        if 'MPI startup():' in line:
            line=line.split('MPI startup():',1)[1].strip()
        match=re.match(r'^\s*(\d+)\s+(\d+)\s+(\S+)\s+(\{[0-9,\s-]+\}|\d+)\s*$',line)
        if not match or match.group(3) not in nodes:
            continue
        rank=int(match.group(1))
        cpus=set()
        for token in re.split(r'[,\s]+',match.group(4).strip('{} ')):
            if not token: continue
            if '-' in token:
                first,last=map(int,token.split('-'))
                cpus.update(range(first,last+1))
            else: cpus.add(int(token))
        if rank in records and records[rank]!=(match.group(3),cpus):
            raise ValueError('Conflicting MPI placement records')
        records[rank]=(match.group(3),cpus)
    if set(records)!=set(range(ranks)):
        return dict(verified=False,reason='Startup mapping format unrecognized or incomplete',
                    parsed_ranks=len(records))
    expected={nodes[0]:ranks} if ranks<=48 else {nodes[0]:48,nodes[1]:48}
    actual=dict(Counter(host for host,cpus in records.values()))
    if actual!=expected: raise ValueError('Unexpected host distribution: '+str(actual))
    used={host:set() for host in expected}
    for host,cpus in records.values():
        if not cpus or used[host]&cpus: raise ValueError('Overlapping or empty rank CPU masks')
        used[host].update(cpus)
    return dict(verified=True,ranks_per_host=actual,
                cpu_masks={str(rank):sorted(cpus) for rank,(host,cpus) in sorted(records.items())})


def measure(folder, ranks, nodes):
    status=json.loads((folder/'status.json').read_text())
    if (status['steps']!=10 or status['rejected_steps']!=0 or status['mpi_ranks']!=ranks
        or status['completed'] or status['error']!=CAP_ERROR
        or int((folder/'exit_code.txt').read_text())!=1):
        raise ValueError('Expected exactly ten accepted steps and the intentional cap stop')
    with (folder/'history.csv').open(newline='') as stream:
        history=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    if len(history)!=11 or [int(row['step']) for row in history]!=list(range(11)):
        raise ValueError('History must contain the initial state and ten accepted steps')
    physical=('T_min','T_max','integral_rho','integral_rhoE')
    for row in history:
        if not all(math.isfinite(row[key]) for key in physical) or row['integral_rho']<=0:
            raise ValueError('Invalid physical observables')
    for row in history[1:]:
        if not all(math.isfinite(row[key]) and row[key]>0 for key in
                   ('dt_star','step_seconds','dt_advection','dt_diffusion','dt_combined')):
            raise ValueError('Invalid timing or adaptive timestep values')
        if any(row[key]!=0 for key in ('rejected','newton_iterations','gmres_iterations',
                                       'jacobian_products','preconditioner_builds','chemistry_linear_solves')):
            raise ValueError('Unexpected rejection or implicit work in SSPRK3 check')
    # Exclude initial loading and the first two RK steps from warm statistics.
    warm=history[3:]
    cycles=[history[i]['wall_seconds']-history[i-1]['wall_seconds'] for i in range(3,len(history))]
    if not all(math.isfinite(value) and value>0 for value in cycles):
        raise ValueError('Invalid wall-clock history intervals')
    return dict(passed=True,folder=str(folder),ranks=ranks,
        median_step_cycle_seconds=statistics.median(cycles),
        median_rk_seconds=statistics.median(row['step_seconds'] for row in warm),
        median_dt_star=statistics.median(row['dt_star'] for row in warm),
        reached_time_star=history[-1]['time_star'],solver_wall_seconds=status['wall_seconds'],
        placement=placement((folder/'run.log').read_text(errors='replace'),ranks,nodes),
        initial=history[0],final=history[-1])


def summarize(root):
    root=Path(root)
    nodes=(root/'allocated_hosts.txt').read_text().splitlines()
    if len(nodes)!=2: raise ValueError('Expected two recorded allocated hosts')
    report=dict(scope='Ten-step initial-state rank comparison; no production trajectory',
                allocated_cores=96,active_rank_counts=list(RANKS),runs={},errors=[],
                notes=['Warm statistics exclude the first two RK steps and initialization.',
                       'Step cycles include adaptive preparation and history-every-step diagnostics.',
                       'One short trajectory per configuration; timing variability is not quantified.',
                       'Allocated resources remain 96 cores even for fewer active ranks.'])
    for case in CASES:
        runs={}
        for ranks in RANKS:
            try: runs[str(ranks)]=measure(root/('r'+str(ranks))/case,ranks,nodes)
            except (OSError,ValueError,KeyError) as error:
                runs[str(ranks)]=dict(passed=False,ranks=ranks,error=str(error))
                report['errors'].append(case+' r'+str(ranks)+': '+str(error))
        valid=[run for run in runs.values() if run['passed']]
        baseline=runs['12']
        if baseline['passed']:
            # Test nonzero physical observables against the same trajectory on 12 ranks.
            keys=['T_min','T_max','integral_rho','integral_rhoE','time_star']+[
                key for key in baseline['final'] if key.startswith('integral_rhoY_')]
            for run in valid:
                run['speedup_vs_12']=baseline['median_step_cycle_seconds']/run['median_step_cycle_seconds']
                run['parallel_efficiency_vs_12']=run['speedup_vs_12']/(run['ranks']/12.)
                error=max(abs(run['final'][key]-baseline['final'][key])/
                    max(abs(run['final'][key]),abs(baseline['final'][key]),1e-300) for key in keys)
                run['max_relative_final_observable_difference_vs_12']=error
                if error>1e-8:
                    report['errors'].append(case+' r'+str(run['ranks'])+': physical observables differ by '+str(error))
        best=min(valid,key=lambda run:run['median_step_cycle_seconds'])['ranks'] if valid else None
        report['runs'][case]=dict(measurements=runs,lowest_measured_seconds_per_step_ranks=best)
    # Histories contain inf for inactive chemistry/initial estimates; encode these as null.
    def clean(value):
        if isinstance(value,float) and not math.isfinite(value): return None
        if isinstance(value,dict): return {key:clean(item) for key,item in value.items()}
        if isinstance(value,list): return [clean(item) for item in value]
        return value
    (root/'rank_summary.json').write_text(json.dumps(clean(report),indent=2,allow_nan=False)+'\n')
    columns=('case','ranks','median_step_cycle_seconds','median_rk_seconds','median_dt_star',
             'speedup_vs_12','parallel_efficiency_vs_12','placement_verified','passed')
    with (root/'rank_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for case,data in report['runs'].items():
            for ranks in RANKS:
                run=data['measurements'][str(ranks)]
                row={key:run.get(key,'') for key in columns}
                row.update(case=case,placement_verified=run.get('placement',{}).get('verified',False))
                writer.writerow(row)
    print('Case                  ranks  cycle_s   RK_s      dt_star      speedup12 placement')
    for case,data in report['runs'].items():
        for ranks in RANKS:
            run=data['measurements'][str(ranks)]
            if not run['passed']:
                print('{:22s} {:5d} FAILED: {}'.format(case,ranks,run['error']));continue
            print('{:22s} {:5d} {:8.4f} {:8.4f} {:12.5g} {:9.3f} {}'.format(case,ranks,
                run['median_step_cycle_seconds'],run['median_rk_seconds'],run['median_dt_star'],
                run.get('speedup_vs_12',float('nan')),
                'verified' if run['placement']['verified'] else 'inspect run.log'))
        print('  Lowest measured step time: {} ranks'.format(data['lowest_measured_seconds_per_step_ranks']))
    for error in report['errors']: print('CHECK: '+error)
    print('Summary: '+str(root/'rank_summary.csv'))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    result=summarize(parser.parse_args().folder)
    raise SystemExit(bool(result['errors']))
