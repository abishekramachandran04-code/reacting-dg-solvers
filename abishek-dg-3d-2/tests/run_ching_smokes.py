#!/usr/bin/env python3
"""Bounded correction checks: ten fixed steps, hard limit ten, no retries.

An optional saved pre-change executable enables an Aswin regression comparison.
The existing reacting flame-profile case is a robustness probe: an inadmissible
cell mean is recorded as a rejection, never replaced with nonconservative repair.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

import cantera as ct
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'verification/reference_suite'))
from common import ROOT, launch, read_case, rows, save, sha


def inventories(folder, case):
    history=rows(folder/'history.csv')
    gas=ct.Solution(str(ROOT/case['Physics']['mechanism']))
    element_weights=np.array([[gas.n_atoms(k,e)*gas.atomic_weights[e]/gas.molecular_weights[k]
        for k in range(gas.n_species)] for e in range(gas.n_elements)])
    species=np.array([[h['integral_rhoY_'+name] for name in gas.species_names[:-1]]
        for h in history])
    mass=np.array([h['integral_rho'] for h in history])
    species=np.column_stack((species,mass-species.sum(axis=1)))
    elements=species@element_weights.T
    report={'mass_relative_drift':float((mass[-1]-mass[0])/mass[0]),
        'energy_relative_drift':float((history[-1]['integral_rhoE']-history[0]['integral_rhoE'])/
                                     history[0]['integral_rhoE']),
        'element_relative_drift':{name:float((elements[-1,e]-elements[0,e])/elements[0,e])
            for e,name in enumerate(gas.element_names) if elements[0,e]>0}}
    if (folder/'final.csv').exists():
        state=np.genfromtxt(folder/'final.csv',delimiter=',',names=True)
        report.update(min_nodal_mass_fraction=float(min(state['Y_'+name].min() for name in gas.species_names)),
                      min_nodal_temperature=float(state['T'].min()),max_nodal_temperature=float(state['T'].max()))
        if report['min_nodal_mass_fraction'] < -1.01e-12:
            raise AssertionError('Final nodal species violate backend tolerance')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,default=ROOT/'build/reactive_euler_3d')
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()): parser.error('Choose a new output directory')
    args.output.mkdir(parents=True,exist_ok=True)
    profile=read_case(ROOT/'cases/tgv/reacting_hllc_8_p1.prm')
    profile['Time'].update(dt='1e-10',**{'final time':format(1e-9*(1-1e-12),'.17g'),
        'dt max':'1e-10','max steps':'10','max retries':'0'})
    profile['Output'].update(snapshots='true',**{'csv snapshots':'true',
        'every steps':'10','history every steps':'1'})
    smooth=copy.deepcopy(profile)
    smooth['Initial'].update(temperature='1300',composition=
        'H2:0.02,O2:0.2,H2O:0.01,H:0.0001,O:0.0001,OH:0.0001,HO2:0.0001,H2O2:0.0001,N2:0.7695')
    smooth['Taylor Green']['thermodynamics']='uniform_temperature'
    inert=read_case(ROOT/'cases/tgv/compressible_hllc_8_p1.prm')
    inert['Time']=copy.deepcopy(profile['Time'])
    inert['Output']=copy.deepcopy(profile['Output'])
    jobs=[]
    if args.baseline: jobs.append(('baseline_aswin',profile,'aswin',6,args.baseline,False))
    jobs += [('current_aswin',profile,'aswin',6,args.binary,False),
             ('ching_profile_r6',profile,'ching',6,args.binary,True),
             ('ching_profile_r1',profile,'ching',1,args.binary,True),
             ('ching_smooth_r6',smooth,'ching',6,args.binary,False),
             ('ching_smooth_r1',smooth,'ching',1,args.binary,False),
             ('ching_nonreacting',inert,'ching',6,args.binary,False)]
    report={'scope':'Ten fixed steps per invocation, hard max steps 10, max retries 0; no long run',
            'binary_sha256':sha(args.binary),'runs':{}}
    for name,template,method,ranks,binary,allow_mean_rejection in jobs:
        case=copy.deepcopy(template);case['Numerics']['correction']=method
        assert int(case['Time']['max steps'])<=15 and int(case['Time']['max retries'])==0
        folder=args.output/name
        print('Checking '+name,flush=True)
        try: launch(binary,case,folder,ranks,bind_to='core')
        except subprocess.CalledProcessError:
            if not allow_mean_rejection: raise
        status=json.loads((folder/'status.json').read_text())
        if status['steps']>10: raise AssertionError('Smoke exceeded hard step limit')
        item={'status':status,'correction_statistics':json.loads((folder/'correction_statistics.json').read_text()),
              'inventories':inventories(folder,case)}
        if not status['completed']:
            log=(folder/'run.log').read_text()
            if not allow_mean_rejection or 'inadmissible pre-correction cell mean' not in log:
                raise AssertionError('Unexpected smoke failure: '+name)
            item['expected_limitation']='BR2 stage has an inadmissible original mean; conservative limiter rejects it'
        else:
            if status['steps']!=10: raise AssertionError('Expected exactly ten accepted steps')
            audit=item['inventories']
            if max(abs(audit[k]) for k in ('mass_relative_drift','energy_relative_drift'))>1e-10:
                raise AssertionError('Conserved mass/energy drift')
            if method=='ching':
                if item['correction_statistics']['clipped_nodes']!=0: raise AssertionError('Ching clipped species')
                if max(map(abs,audit['element_relative_drift'].values()),default=0)>1e-10:
                    raise AssertionError('Ching changed elemental inventories')
        report['runs'][name]=item;save(args.output/'report.json',report)

    if args.baseline:
        comparisons={}
        for filename in ('initial.csv','final.csv'):
            identical=sha(args.output/'baseline_aswin'/filename)==sha(args.output/'current_aswin'/filename)
            comparisons[filename]=identical
            if not identical: raise AssertionError('Default Aswin saved-state regression')
        report['aswin_saved_states_byte_identical']=comparisons
    first=np.genfromtxt(args.output/'ching_smooth_r1/final.csv',delimiter=',',names=True)
    last=np.genfromtxt(args.output/'ching_smooth_r6/final.csv',delimiter=',',names=True)
    fields=['rho','rhou','rhov','rhow','rhoE']+[key for key in first.dtype.names if key.startswith('rhoY_')]
    mpi_error=max(float(np.max(np.abs(first[key]-last[key]))/max(1.,np.max(np.abs(first[key])))) for key in fields)
    if mpi_error>2e-12: raise AssertionError('One/six-rank state difference')
    report['one_six_rank_max_scaled_state_difference']=mpi_error
    save(args.output/'report.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
