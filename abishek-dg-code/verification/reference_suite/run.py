#!/usr/bin/env python3
"""Run ignition, planar flame and shock-fixed ZND comparisons (user launched)."""
import argparse
import math
from datetime import datetime
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from common import HERE, ROOT, check_data, launch, read, save, sha
import pelec

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",choices=["all","ignition","flame","detonation"],default="all")
    p.add_argument("--mode",choices=["smoke","baseline","refined"],default="baseline")
    p.add_argument("--ranks",type=int,default=4)
    p.add_argument("--build",type=Path,default=ROOT/"build-cantera")
    p.add_argument("--data",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--pelec-build",type=Path,default=HERE/"external/build.json")
    p.add_argument("--cells",type=int); p.add_argument("--degree",type=int,default=2)
    p.add_argument("--projection",choices=["l2","nodal"],default="l2",
                   help="Initial-data mapping only: conservative L2 (default) or EOS-consistent nodal interpolation")
    p.add_argument("--br2-eta",type=float,help="BR2 penalty: default 2 for p=0 (consistent two-point diffusion), otherwise 4")
    p.add_argument("--fixed-dt",type=float); p.add_argument("--final-time",type=float)
    p.add_argument("--dt-mode",choices=["adaptive","fixed"],help="Default adaptive; --fixed-dt selects fixed mode")
    p.add_argument("--dt-max",type=float,help="Optional cap on the adaptive timestep")
    p.add_argument("--dt-growth",type=float,default=1.25)
    p.add_argument("--cfl",type=float,default=.15)
    p.add_argument("--diffusion-cfl",type=float,default=.5)
    p.add_argument("--chemistry-cfl",type=float,default=.5)
    p.add_argument("--chemistry-estimator",choices=["cantera_bound","cantera_bound_dg","cantera","finite_difference"],default="cantera_bound")
    p.add_argument("--integrator",choices=["lserk2","lserk3","lserk4","imex"],default="lserk2")
    p.add_argument("--progress-every",type=int,default=100)
    p.add_argument("--initialize-only",action="store_true")
    p.add_argument("--skip-pelec",action="store_true",help="DG-only diagnostic; cannot validate flame")
    p.add_argument("--pelec-cells",type=int,default=1024)
    p.add_argument("--pelec-dt",type=float,default=1e-9)
    a=p.parse_args(argv); cases=["ignition","flame","detonation"] if a.case=="all" else [a.case]
    if a.br2_eta is None: a.br2_eta=2.0 if a.degree==0 else 4.0
    a.dt_mode=a.dt_mode or ("fixed" if a.fixed_dt is not None else "adaptive")
    if a.dt_mode=="adaptive" and a.fixed_dt is not None: p.error("Use --dt-max to cap adaptive steps; --fixed-dt selects fixed steps")
    if a.dt_mode=="fixed" and a.dt_max is not None: p.error("dt-max applies only to adaptive mode")
    if a.ranks<1 or a.degree<0 or a.degree>8: p.error("Invalid MPI ranks / degree (supported: 0 through 8)")
    if a.cells and a.cells<a.ranks: p.error("Each rank needs at least one cell")
    for name in ["fixed_dt","dt_max","final_time","cfl","diffusion_cfl","chemistry_cfl","dt_growth","br2_eta"]:
        value=getattr(a,name)
        if value is not None and (not math.isfinite(value) or value<=0): p.error(f"{name} must be positive and finite")
    if a.diffusion_cfl>1 or a.chemistry_cfl>1 or a.dt_growth<1: p.error("diffusion/chemistry CFL must be <=1; dt-growth must be >=1")
    if a.final_time is not None and a.final_time<=0: p.error("final-time must be positive")
    if a.pelec_dt<=0: p.error("pelec-dt must be positive")
    binary=(a.build/"reactive_reference_benchmark").resolve()
    if not binary.is_file(): p.error(f"Build reactive_reference_benchmark first: {binary}")
    data=(a.data or HERE/("data_smoke" if a.mode=="smoke" else "data")).resolve()
    meta={c:check_data(data,c) for c in cases}
    if "ignition" in cases and a.final_time is not None and a.final_time>meta["ignition"]["final_time_s"]:
        p.error("Ignition reference ends at 200 microseconds; regenerate the reference before extending")
    if a.mode!="smoke" and any(m.get("smoke_only") for m in meta.values()):
        p.error("Smoke initialization cannot be used as validation data")
    run_pele=("flame" in cases and not a.skip_pelec and not a.initialize_only and a.mode!="smoke")
    reference=None
    if run_pele:
        if not a.pelec_build.is_file(): p.error("Build the pinned reference first: python3 verification/reference_suite/pelec.py build")
        reference=read(a.pelec_build)
        if sha(reference["binary"])!=reference["binary_sha256"]: p.error("PeleC binary changed; rebuild its manifest")
        if reference["mechanism_sha256"]!=sha(data/"LiDryer.yaml"): p.error("Mechanisms differ between solvers")
        if a.pelec_cells<4 or a.pelec_cells%4: p.error("pelec-cells must be a positive multiple of four")
    out=(a.output or ROOT/"verification/results"/f"reference_{a.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    out.mkdir(parents=True,exist_ok=False); frozen=out/"references"; shutil.copytree(data,frozen)
    manifest=dict(mode=a.mode,smoke_only=a.mode=="smoke",cases={},
        numerics=dict(flux="hllc with LF fallback",diffusion="BR2 for flame; off for homogeneous ignition and inviscid ZND",
            br2_eta=a.br2_eta,degree_zero_transport="two-point diffusion with coefficient eta/2" if a.degree==0 else None,
            reconstruction="conservative",mass="exact full",correction="aswin",
            projection=a.projection,
            limiter="original compact subcell WENO for detonation; off for smooth cases",ihme=False),
        binary_sha256=sha(binary),driver_sha256=sha(HERE/"Benchmark.cc"),pelec_build=reference,
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    save(out/"manifest.json",manifest)
    failed=False
    for case in cases:
        m=meta[case]; directory=out/case; directory.mkdir()
        factor=2 if a.mode=="refined" else 1
        cells=a.cells or {"ignition":max(4,a.ranks),"flame":256*factor,"detonation":400*factor}[case]
        if case=="detonation" and cells%4: raise ValueError("Detonation cell count must be divisible by 4 to put the initial shock on a face")
        dt=a.fixed_dt or {"ignition":1e-9/factor,"flame":5e-10/factor,
            "detonation":.02*m["length_m"]/(cells*(2*a.degree+1)*m.get("D_m_s",1))}[case]
        end=a.final_time or m["final_time_s"]
        if a.mode=="smoke":
            cells=a.cells or (max(4,a.ranks) if case=="ignition" else 32 if case=="flame" else 40)
            dt=a.fixed_dt or min(dt,1e-11,a.dt_max or float("inf")); end=5*dt
        command=["mpirun","--bind-to","none","-np",a.ranks,binary,
            "--case",case,"--mechanism",frozen/"LiDryer.yaml","--initial",frozen/f"{case}_initial.csv",
            "--output",directory,"--cells",cells,"--degree",a.degree,"--integrator",a.integrator,
            "--br2-eta",a.br2_eta,
            "--projection",a.projection,
            "--dt-mode",a.dt_mode,"--final-time",end,"--history-dt",end/1000,
            "--cfl",a.cfl,"--diffusion-cfl",a.diffusion_cfl,"--chemistry-cfl",a.chemistry_cfl,
            "--chemistry-estimator",a.chemistry_estimator,"--dt-growth",a.dt_growth,
            "--max-steps",6 if a.mode=="smoke" else 2000000,"--progress-every",a.progress_every]
        if a.dt_mode=="fixed": command.extend(["--fixed-dt",dt])
        elif a.mode=="smoke" or a.dt_max is not None:
            command.extend(["--dt-max",min(dt,a.dt_max or dt) if a.mode=="smoke" else a.dt_max])
        if a.mode=="smoke": command.extend(["--smoke-steps",5])
        if a.initialize_only: command.append("--initialize-only")
        manifest["cases"][case]=dict(command=list(map(str,command)),cells=cells,degree=a.degree,
            dt=dt if a.dt_mode=="fixed" else None,dt_mode=a.dt_mode,end=end,status="running")
        save(out/"manifest.json",manifest)
        try:
            launch(command,directory/"run.log")
            if a.mode=="smoke" and not a.initialize_only and read(directory/"status.json")["steps"]!=5:
                raise RuntimeError("Smoke must execute exactly five timesteps")
            if case=="flame" and run_pele:
                for label,rf in [("coarse",1),("fine",2)]:
                    refdir=directory/f"pelec_{label}"; refdir.mkdir()
                    pelec.write_input(refdir/"inputs",frozen/"flame_pmf.dat",a.pelec_cells*rf,end,a.pelec_dt/rf)
                    started=time.monotonic()
                    launch(["mpirun","--bind-to","none","-np",a.ranks,reference["binary"],"inputs"],refdir/"run.log",cwd=refdir)
                    save(refdir/"timing.json",dict(wall_s=time.monotonic()-started,ranks=a.ranks,
                        cells=[4,4,a.pelec_cells*rf],dt=a.pelec_dt/rf))
                    plots=sorted(p for p in refdir.glob("plt[0-9]*") if (p/"Header").is_file())
                    if not plots: raise RuntimeError("PeleC wrote no plotfiles")
                    pelec.extract(plots[-1],refdir/"final.csv")
                    if abs(read(refdir/"final.json")["time_s"]-end)>max(1e-15,end*1e-8):
                        raise RuntimeError("PeleC final plot time differs from requested comparison time")
            manifest["cases"][case]["status"]="completed"
        except Exception as exc:
            failed=True; manifest["cases"][case]["status"]="failed"; manifest["cases"][case]["error"]=str(exc)
            print("FAILED",case,str(exc),flush=True)
        finally: save(out/"manifest.json",manifest)
    from analyze import analyze
    analyze(out)
    print("RESULTS",out,flush=True)
    return int(failed)

if __name__=="__main__": sys.exit(main())
