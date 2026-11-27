#!/usr/bin/env python3
"""Build an unmodified, pinned FLEXI reference with BR2 and exact GLL mass."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
PIN='8983bcb13f3fe8337bbef1cde672bc18221f0a1b'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    src=ROOT/'build/external/flexi-src'
    build=ROOT/'build/external/flexi-build'
    src.parent.mkdir(parents=True,exist_ok=True)
    if not src.exists():
        subprocess.run(['git','clone','https://github.com/flexi-framework/flexi.git',str(src)],check=True)
        subprocess.run(['git','checkout','--detach',PIN],cwd=src,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain'],cwd=src,text=True).strip()
    if commit!=PIN or dirty:
        raise SystemExit('Expected a clean FLEXI checkout at '+PIN+'; existing source was not modified')
    options=dict(CMAKE_BUILD_TYPE='Release',FLEXI_EQNSYSNAME='navierstokes',
        FLEXI_TESTCASE='taylorgreenvortex',FLEXI_LIFTING='br2',FLEXI_NODETYPE='GAUSS-LOBATTO',
        FLEXI_EXACT_MASSMATRIX='ON',FLEXI_PARABOLIC='ON',FLEXI_SPLIT_DG='OFF',
        FLEXI_FV='OFF',FLEXI_VISCOSITY='constant',FLEXI_UNITTESTS='OFF',FLEXI_PERFORMANCE_IPO='OFF')
    # Ubuntu's static HDF5 archive may lack PIC, whereas FLEXI links a shared library.
    lib=Path('/usr/lib/x86_64-linux-gnu/hdf5/openmpi')
    if (lib/'libhdf5.so').exists() and (lib/'libhdf5_fortran.so').exists():
        options.update(HDF5_C_LIBRARY_hdf5=str(lib/'libhdf5.so'),
            HDF5_Fortran_LIBRARY_hdf5=str(lib/'libhdf5.so'),
            HDF5_Fortran_LIBRARY_hdf5_fortran=str(lib/'libhdf5_fortran.so'))
    subprocess.run(['cmake','-S',str(src),'-B',str(build),
                    *[f'-D{k}={v}' for k,v in options.items()]],check=True)
    subprocess.run(['cmake','--build',str(build),'--target','flexi','-j',str(a.jobs)],check=True)
    report=dict(commit=commit,dirty=dirty,options=options,binary=str(build/'bin/flexi'))
    (build/'reference_build.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
