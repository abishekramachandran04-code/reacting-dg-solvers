#!/usr/bin/env python3
"""Compare the nonuniform five-step fingerprints written by CTest on 1/4 ranks."""
from pathlib import Path
import sys
import numpy as np

def main(build):
    build=Path(build)
    a=np.atleast_1d(np.genfromtxt(build/'time_integrators_1.csv',delimiter=',',names=True,dtype=None,encoding='utf8'))
    b=np.atleast_1d(np.genfromtxt(build/'time_integrators_4.csv',delimiter=',',names=True,dtype=None,encoding='utf8'))
    for key in ['scheme','cell','xi','component']:
        if not np.array_equal(a[key],b[key]):raise SystemExit('Fingerprint layouts differ')
    for scheme in np.unique(a['scheme']):
        mask=a['scheme']==scheme;x=a['value'][mask];y=b['value'][mask]
        error=float(np.max(abs(x-y)/np.maximum(1.,abs(x))))
        print(f'{scheme}: max component-scaled 1-vs-4-rank difference {error:.6g}')
        if error>5e-9:raise SystemExit('MPI equivalence failed for '+scheme)
    print('MPI equivalence PASS (five steps, nonuniform reacting BR2 state)')

if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'build-cantera')
