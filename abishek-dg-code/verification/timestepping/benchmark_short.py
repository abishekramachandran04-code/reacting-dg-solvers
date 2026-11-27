#!/usr/bin/env python3
"""Matched five-step timing/field checks; never runs a full simulation."""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['before','after'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--hot-only',action='store_true',help='Only the saved ignition-rise state')
    p.add_argument('--uncapped',action='store_true',help='Five-step adaptive stability check without the small timing cap')
    a=p.parse_args();out=a.output.resolve();binary=a.binary.resolve()
    if not (1<=a.repeats<=3):p.error('Use one to three repeats of exactly five steps')
    out.mkdir(parents=True,exist_ok=True)
    data=ROOT/'verification/reference_suite/data'
    hot=out/'ignition_hot_initial.csv'
    if not hot.exists():
        ref=np.genfromtxt(data/'ignition_reference.csv',delimiter=',',names=True)
        row=ref[np.argmin(abs(ref['time']-81e-6))]
        species=[n[2:] for n in ref.dtype.names if n.startswith('Y_')]
        rows=[[x,row['rho'],0,row['T'],row['p']]+[row['Y_'+s] for s in species] for x in [0.,.001]]
        np.savetxt(hot,rows,delimiter=',',header=','.join(['x','rho','u','T','p']+species),comments='',fmt='%.17g')
    spec=importlib.util.spec_from_file_location('time_benchmark_options',HERE/'run.py')
    driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    phase=out/a.phase;phase.mkdir(exist_ok=True)
    record=dict(binary=str(binary),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                hot_only=a.hot_only,uncapped=a.uncapped,runs={})
    states=[
        ('ignition_cold','ignition',data/'ignition_initial.csv',4,1,1e-9),
        ('ignition_hot','ignition',hot,4,1,1e-11),
        ('flame','flame',data/'flame_initial.csv',512,4,5e-10)]
    if a.hot_only:states=[state for state in states if state[0]=='ignition_hot']
    for label,case,initial,cells,ranks,cap in states:
      for name,(method,split) in driver.SCHEMES.items():
        entries=[]
        for repeat in range(a.repeats):
          folder=phase/f'{label}_{name}_{repeat}'
          folder.mkdir(exist_ok=True)
          cmd=['mpirun','--bind-to','none','-np',str(ranks),str(binary),
            '--case',case,'--mechanism',str(data/'LiDryer.yaml'),'--initial',str(initial),
            '--output',str(folder),'--cells',str(cells),'--degree','3','--projection','nodal',
            '--integrator',method,'--implicit-split',split,'--final-time','1e-5',
            '--dt-mode','adaptive','--dt-max','inf' if a.uncapped else str(cap),'--cfl','.15',
            '--smoke-steps','5','--progress-every','1','--history-dt','1',
            '--chemistry-quadrature','gauss','--chemistry-gauss-points','0','--correction','aswin']
          env=os.environ.copy()
          for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','DEAL_II_NUM_THREADS']:env[key]='1'
          with (folder/'run.log').open('w') as stream:
            result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
          if result.returncode:raise RuntimeError(f'{folder}: see run.log')
          status=json.loads((folder/'status.json').read_text())
          if status['steps']!=5 or status['retries']!=0:raise RuntimeError(f'Unexpected steps/retries: {folder}')
          log=np.atleast_1d(np.genfromtxt(folder/'solver_steps.csv',delimiter=',',names=True))
          macro=np.atleast_1d(np.genfromtxt(folder/'timesteps.csv',delimiter=',',names=True))
          entries.append(dict(directory=str(folder.relative_to(out)),status=status,
            steady_integration_ms=float(np.median(log['integration_wall'][1:])*1000),
            steady_macro_estimation_ms=float(np.median(macro['estimation_wall'][1:])*1000)))
        key=label+'_'+name
        record['runs'][key]=entries
        print(a.phase,key,'step_ms',round(float(np.median([v['steady_integration_ms'] for v in entries])),4),
              'estimate_ms',round(float(np.median([v['steady_macro_estimation_ms'] for v in entries])),4),flush=True)
        save(phase/'timing.json',record)
    print('RESULTS',phase,flush=True)

if __name__=='__main__':main()
