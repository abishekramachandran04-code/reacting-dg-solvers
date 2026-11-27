#!/usr/bin/env python3
"""Run and resume the six 1D time-integration benchmarks on WSL."""
import argparse
from collections import Counter
import fcntl
import importlib.util
import itertools
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from cases import HERE, MESHES, ROOT, prepare, variants, verified
from common import launch, read, sha
from pele_reference import checked_build, levels, run as run_pelec

old_driver = HERE.parent/"timestepping/run.py"
spec = importlib.util.spec_from_file_location("baseline_timestepping", old_driver)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
SCHEMES = baseline.SCHEMES


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def items(text, choices, parser):
    values = text.split(",")
    if len(values)!=len(set(values)) or not set(values)<=set(choices):
        parser.error(f"Choose distinct entries from {','.join(choices)}")
    return values


def tasks(a):
    for family in a.cases:
        for variant in variants(family, a.mode):
            meshes = MESHES[family] if a.mode=="full" else MESHES[family][:1]
            for n, p in itertools.product(meshes, a.degrees):
                settings = [(s, scale, "tight" if s.endswith("_bdf") else "default", "candidate")
                            for s in a.schemes for scale in a.scales]
                if a.mode=="full":
                    if family not in ("ignition","sweep"):
                        # Two independent temporal refinements on this spatial operator.
                        settings += [("ssprk3", min(a.scales)/f, "default", r)
                                     for f,r in [(2,"reference_coarse"),(4,"reference_fine")]]
                for scheme, scale, tol, role in settings:
                    yield dict(family=family, variant=variant, cells=n, degree=p, scheme=scheme,
                               scale=scale, tolerance=tol, role=role,
                               ranks=1 if family in ("ignition","sweep") else min(n,a.ranks))


def key(t):
    return (f"{t['variant']}_N{t['cells']}_p{t['degree']}_{t['scheme']}_"
            f"{t['scale']:.10g}_{t['tolerance']}_{t['role']}")


def execute(a, output, binary, job, folder, meta, runs):
    name = key(job)
    if name in runs and runs[name]["state"]=="complete":
        prior = runs[name]
        for f, digest in prior["files"].items():
            if sha(output/prior["dir"]/f)!=digest:
                raise ValueError(f"Completed run changed: {name}/{f}")
        return
    dest = Path(mkdtemp(prefix=name+"_", dir=output/"runs"))
    method, split = SCHEMES[job["scheme"]]
    scale = job["scale"]
    end = meta["end"]
    homogeneous = job["family"] in ("ignition", "sweep")
    cmd = ["mpirun","--bind-to","none","-np",job["ranks"],binary,"--case",meta["solver_case"],
           "--initial",folder/"initial.csv","--mechanism",folder/"mechanism.yaml","--output",dest,
           "--degree",job["degree"],"--cells",job["cells"],"--projection","nodal","--correction","aswin",
           "--chemistry-quadrature","gauss","--chemistry-gauss-points",0,
           "--integrator",method,"--implicit-split",split,"--dt-mode","adaptive",
           "--chemistry-estimator","cantera_bound","--cfl",.15*scale,"--diffusion-cfl",.5*scale,
           "--chemistry-cfl",.5*scale,"--final-time",end,"--bdf-rtol",1e-10,
           "--bdf-atol",1e-15,"--max-steps",20000000,
           "--history-dt",end/(1000 if homogeneous and a.mode=="full" else 40),
           "--snapshots",4 if job["variant"] in ("hotspot","diffusion") and a.mode!="smoke" else 0,
           "--progress-every",1 if a.mode=="smoke" else (1000 if homogeneous else 100)]
    if a.mode=="smoke":
        cmd += ["--dt-max",end/5]
    rel = str(dest.relative_to(output))
    entry = dict(**job, dir=rel, state="running", cmd=list(map(str,cmd)))
    runs[name] = entry
    write(output/"runs.json",runs)
    try:
        launch(cmd,dest/"run.log",cwd=ROOT)
        s = read(dest/"status.json")
        if not s["completed"] or abs(s["time_s"]-end)>1e-12*end or (a.mode=="smoke" and s["steps"]!=5):
            raise RuntimeError(f"Incorrect end time or step count in {dest}")
        outputs = ["status.json","history.csv","initial.csv","final.csv","timesteps.csv","solver_steps.csv"]
        if a.mode!="smoke" and job["variant"] in ("hotspot","diffusion"):
            outputs += [f"snapshot_{i}.csv" for i in (1,2,3)]
        entry.update(state="complete", files={f:sha(dest/f) for f in outputs})
    except Exception as exc:
        entry.update(state="failed", error=str(exc))
        raise
    finally:
        write(output/"runs.json",runs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["smoke","pilot","full"],default="pilot")
    p.add_argument("--cases",default=",".join(MESHES))
    p.add_argument("--schemes",default=",".join(SCHEMES))
    p.add_argument("--degrees", help="CSV, default pilot/smoke: 2; full: 1,2,3")
    p.add_argument("--scales",help="Factors multiplying all explicit CFL limits; full default 1,.5")
    p.add_argument("--ranks",type=int,default=4)
    p.add_argument("--output",type=Path)
    p.add_argument("--build",type=Path,default=ROOT/"build-cantera")
    p.add_argument("--pelec-build",type=Path,default=Path.home()/"pelec-reference/build.json")
    p.add_argument("--phase",choices=["all","references","recover","dg","analyze"],default="all",
                   help="recover verifies saved PeleC references without starting any simulations")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--plan",action="store_true")
    a = p.parse_args()
    a.cases = items(a.cases,MESHES,p)
    a.schemes = items(a.schemes,SCHEMES,p)
    a.degrees = [int(s) for s in items(a.degrees or ("1,2,3" if a.mode=="full" else "2"),
                                      [str(i) for i in range(9)],p)]
    a.scales = [float(s) for s in (a.scales or ("1,.5" if a.mode=="full" else "1")).split(",")]
    if a.ranks<1 or not all(0<s<=1 for s in a.scales) or len(set(a.scales))!=len(a.scales):
        p.error("Use positive ranks and distinct scale factors in (0,1]")
    output = (a.output or HERE.parent/"results"/f"regimes_{a.mode}").resolve()
    if a.phase=="analyze":
        from report import analyze
        analyze(output)
        return
    jobs = list(tasks(a))
    pele_variants = set(a.cases)&{"hotspot","diffusion"}
    print(f"{a.mode}: {len(jobs)} DG runs {dict(Counter(t['role'] for t in jobs))}, "
          f"{2*len(pele_variants)} PeleC runs on grids {levels(a.mode)}. Output {output}",flush=True)
    if a.plan:
        for family in a.cases:
            group = [t for t in jobs if t["family"]==family]
            print(f"{family}: {len(group)} runs, meshes {sorted(set(t['cells'] for t in group))}, "
                  f"p={a.degrees}, variants={variants(family,a.mode)}")
        return
    output.mkdir(parents=True,exist_ok=True)
    lock = (output/".campaign.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    binary = (a.build/"reactive_reference_benchmark").resolve()
    sources = [*HERE.glob("*.py"),old_driver,HERE.parent/"reference_suite/pelec.py",
               HERE.parent/"reference_suite/common.py",HERE.parent/"diagnostics/full_field.py"]
    inputs = dict(mode=a.mode, jobs=jobs, binary=sha(binary),
                  driver={str(f.relative_to(ROOT)):sha(f) for f in sources})
    manifest = output/"manifest.json"
    if manifest.exists():
        previous = read(manifest)
        if not a.resume:
            p.error("Use --resume or choose a new output folder")
        if inputs!=previous:
            # The first driver keyed by basename (both entry points are run.py).
            # Accept its audited manifest only for this reference-recovery migration.
            legacy = {f.name:inputs["driver"][str(f.relative_to(ROOT))] for f in sources}
            legacy["pele_reference.py"] = "62d9cb891045b31d74d7b032ef46fc3b6f834944b7366e050836f2d3da398f17"
            legacy["report.py"] = "96d20fc1a340e3f5862614a2b667fff77372136ded776b661e26bc21c2fe9144"
            before_nonfatal = dict(inputs["driver"])
            before_nonfatal["verification/regimes/run.py"] = "f58b91984ef97f8356a4df742f8a15d3ef0af08d623f954dd3b3b4e91f494817"
            before_nonfatal["verification/regimes/report.py"] = "96d20fc1a340e3f5862614a2b667fff77372136ded776b661e26bc21c2fe9144"
            before_unattended = dict(inputs["driver"])
            before_unattended["verification/regimes/run.py"] = "152fbf44fea9af91d561e4e24cfa29d5d1076b34d0f01c2f713c830371fb8ba3"
            before_unattended["verification/regimes/report.py"] = "a98b6e006e53656544a6b1df59dac7cc4df5574b558088492b9a1b7c87936c61"
            if previous not in (dict(inputs,driver=legacy),dict(inputs,driver=before_nonfatal),
                                dict(inputs,driver=before_unattended)):
                p.error("Resume requires the same configuration, code and binary, or a new output folder")
            backup_name = "manifest.before_unattended_completion.json"
            if previous["driver"]==legacy:
                backup_name = "manifest.before_factory_recovery.json"
            elif previous["driver"]==before_nonfatal:
                backup_name = "manifest.before_nonfatal_references.json"
            backup = output/backup_name
            if not backup.exists():
                write(backup,previous)
            write(manifest,inputs)
    else:
        write(manifest,inputs)
    (output/"runs").mkdir(exist_ok=True)
    (output/"inputs").mkdir(exist_ok=True)
    manifest_hashes = output/"input_hashes.json"
    hashes = read(manifest_hashes) if manifest_hashes.exists() else {}
    inputs_by_name = {}
    for family in a.cases:
        for v in variants(family,a.mode):
            folder = output/"inputs"/v
            if not folder.exists():
                tmp = Path(mkdtemp(prefix=".prepare_",dir=output/"inputs"))
                prepare(tmp,family,v,a.mode)
                tmp.rename(folder)
            meta = verified(folder)
            digest = sha(folder/"case.json")
            if hashes.get(v,digest)!=digest:
                raise ValueError(f"Case inputs changed for {v}")
            hashes[v] = digest
            write(manifest_hashes,hashes)
            inputs_by_name[v] = (folder,meta)
    if pele_variants and a.phase in ("references","recover","all"):
        reference_file = output/"reference_runs.json"
        reference_runs = read(reference_file) if reference_file.exists() else {}
        for v in sorted(pele_variants):
            for n in levels(a.mode):
                folder = inputs_by_name[v][0]
                if a.phase=="recover" and not (folder/f"pelec_N{n}").exists():
                    continue
                reference_key = f"{v}_N{n}"
                entry = dict(state="running",directory=str((folder/f"pelec_N{n}").relative_to(output)))
                reference_runs[reference_key] = entry
                write(reference_file,reference_runs)
                try:
                    build = checked_build(a.pelec_build)
                    run_pelec(folder,n,a.mode,a.ranks,build,recover_only=a.phase=="recover")
                    entry["state"] = "complete"
                except Exception as exc:
                    entry.update(state="failed",error=str(exc))
                    print(f"REFERENCE FAILED {reference_key}: {exc}. Continuing campaign.",file=sys.stderr,flush=True)
                write(reference_file,reference_runs)
    if a.phase in ("references","recover"):
        return
    runs_file = output/"runs.json"
    runs = read(runs_file) if runs_file.exists() else {}
    failures = {}
    for j, task in enumerate(jobs,1):
        print(f"[{j}/{len(jobs)}] {key(task)}",flush=True)
        try:
            execute(a,output,binary,task,*inputs_by_name[task["variant"]],runs)
        except Exception as exc:
            name = key(task)
            print(f"FAILED {name}: {exc}. Continuing with next run.",file=sys.stderr,flush=True)
            failures[name] = str(exc)
            entry = runs.setdefault(name,dict(task))
            entry.update(state="failed",error=str(exc))
            write(runs_file,runs)
    from report import analyze
    analysis_failures = {}
    try:
        analysis_failures = analyze(output,raise_on_failure=False)
    except Exception as exc:
        analysis_failures["campaign_analysis"] = str(exc)
        print(f"ANALYSIS FAILED: {exc}. DG runs have finished.",file=sys.stderr,flush=True)
    reference_file = output/"reference_runs.json"
    reference_runs = read(reference_file) if reference_file.exists() else {}
    unavailable_file = output/"reference_unavailable.json"
    unavailable_references = read(unavailable_file) if unavailable_file.exists() else {}
    completed = sum(runs.get(key(task),{}).get("state")=="complete" for task in jobs)
    status = dict(finished=True,requested=len(jobs),completed=completed,failed_runs=failures,
                  analysis_failures=analysis_failures,
                  unavailable_references=unavailable_references,
                  failed_references={name:r.get("error",r["state"]) for name,r in reference_runs.items()
                                     if r["state"]!="complete"})
    status["all_succeeded"] = (completed==len(jobs) and not analysis_failures
                               and not status["failed_references"] and not unavailable_references)
    write(output/"campaign_status.json",status)
    print(f"CAMPAIGN FINISHED: {completed}/{len(jobs)} DG runs completed, {len(failures)} failed. "
          f"See {output/'campaign_status.json'}",flush=True)


if __name__=="__main__":
    main()
