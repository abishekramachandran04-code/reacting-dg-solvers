#!/usr/bin/env python3
"""Bounded local checks: 8^3 Q3 cells, one probe plus at most ten main steps."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from hpc.pravega.tgv128.campaign import assets,load_case
from verification.reference_suite.common import launch,rows,save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ranks',type=int,default=6)
    parser.add_argument('--binary',type=Path,default=ROOT/'build/reactive_euler_3d')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    records=[]
    for name in assets()['cases']:
        case,plan=load_case(128,3,name)
        case['Mesh']['cells']='8,8,8'
        case['Time'].update(**{'max retries':'0'})
        case['Output'].update(**{'every steps':'1','history every steps':'1'})
        probe=copy.deepcopy(case)
        probe['Time'].update(**{'final time':format(plan['flow_time_s']*1e-12,'.17g'),'max steps':'1'})
        folder=args.output/name
        print('Starting bounded local check: '+name,flush=True)
        status=launch(args.binary,probe,folder/'probe',args.ranks,bind_to='auto')
        limits=rows(folder/'probe/history.csv')[-1]
        dt=min(limits['dt_combined'],float(case['Time']['dt max']))
        case['Time'].update(**{'final time':format(8*dt,'.17g'),'max steps':'10'})
        status=launch(args.binary,case,folder/'timed',args.ranks,bind_to='auto')
        if status['steps']>10 or status['rejected_steps']:
            raise AssertionError('Bounded smoke failed its step/rejection limits')
        config=json.loads((folder/'timed/configuration.json').read_text())
        if config['correction']!=case['Numerics']['correction']:
            raise AssertionError('Wrong correction executed')
        record=dict(name=name,status=status,fluid_gauss_points=config['fluid_gauss_points_per_direction'],
                    correction=config['correction'],end_star=status['time']/plan['flow_time_s'],
                    maximum_total_solver_steps=11,mesh='8^3 elements, p=3')
        records.append(record);save(args.output/'summary.json',records)
        print(json.dumps(record),flush=True)


if __name__=='__main__':main()
