#!/usr/bin/env python3
"""Compare two completed short runs without accepting a different physical setup."""
import argparse
from pathlib import Path
import numpy as np
from common import read, table, save

def compare_runs(first,second):
    ma,mb=read(first/"manifest.json"),read(second/"manifest.json")
    if ma["numerics"]!=mb["numerics"] or ma["binary_sha256"]!=mb["binary_sha256"]:
        raise ValueError("Binary/numerical configuration differs; this is not an MPI equivalence check")
    if set(ma["cases"])!=set(mb["cases"]): raise ValueError("Cases differ")
    for key in ["integrator","dt_mode","dt_max","dt_growth","cfl","diffusion_cfl","chemistry_cfl","chemistry_estimator"]:
        if ma["args"].get(key)!=mb["args"].get(key): raise ValueError(f"Time integration option differs: {key}")
    report={}
    for case in ma["cases"]:
        for key in ["cells","degree","dt","end"]:
            if ma["cases"][case][key]!=mb["cases"][case][key]: raise ValueError(f"{case}: {key} differs")
        if read(first/"references"/f"{case}.json")["files"]!=read(second/"references"/f"{case}.json")["files"]:
            raise ValueError("Input/reference hashes differ")
        sa,sb=read(first/case/"status.json"),read(second/case/"status.json")
        if sa["steps"]!=sb["steps"]: raise ValueError(f"{case}: step counts differ")
        # Use the same relative tolerance as the fields: partition-dependent
        # projection/UV roundoff also perturbs the freshly estimated timestep.
        np.testing.assert_allclose(sa["time_s"],sb["time_s"],rtol=5e-10,atol=1e-25)
        a,b=table(first/case/"final.csv"),table(second/case/"final.csv")
        if a.dtype.names!=b.dtype.names or a.shape!=b.shape: raise ValueError("Output shapes differ")
        errors={}
        for name in a.dtype.names:
            np.testing.assert_allclose(a[name],b[name],rtol=5e-10,atol=1e-11,equal_nan=True,err_msg=f"{case}/{name}")
            finite=np.isfinite(a[name])&np.isfinite(b[name])
            errors[name]=float(np.max(np.abs(a[name][finite]-b[name][finite]))) if finite.any() else None
        report[case]=errors
    save(second/"mpi_comparison.json",report)
    print("MPI EQUIVALENCE PASS",second/"mpi_comparison.json")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("first",type=Path); p.add_argument("second",type=Path)
    a=p.parse_args(); compare_runs(a.first,a.second)
