#!/usr/bin/env python3
"""Launch the two Lv-Ihme 1D cases. Full simulations are user-launched."""
from __future__ import annotations
import argparse
import hashlib
import math
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
from datetime import datetime

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=("premixed", "detonation", "both"), default="both")
    p.add_argument("--mode", choices=("smoke", "pilot", "baseline", "refined"), default="pilot")
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--build", type=Path, default=ROOT / "build")
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--initialize-only", action="store_true")
    p.add_argument("--initialization", choices=("paper_step",), default="paper_step")
    p.add_argument("--integrator", choices=("imex", "lserk2", "lserk3", "lserk4"), default="imex")
    p.add_argument("--implicit-split", choices=("chemistry", "coupled"), default="chemistry")
    p.add_argument("--flux", choices=("lf","hllc","hllc_lm","ihme_hybrid"),default="hllc")
    p.add_argument("--reconstruction",choices=("conservative","ihme_pressure"),default="conservative")
    p.add_argument("--limiter-method",choices=("compact_subcell","ihme_weno"),default="compact_subcell")
    p.add_argument("--limiter",type=int,choices=(0,1))
    p.add_argument("--correction",choices=("aswin","conservative","species"),default="aswin")
    p.add_argument("--jump-threshold",type=float,default=.15)
    p.add_argument("--ihme-pressure-switch",type=float,default=.25)
    p.add_argument("--cells", type=int)
    p.add_argument("--degree", type=int)
    p.add_argument("--final-time", type=float)
    p.add_argument("--dt-max", type=float)
    p.add_argument("--fixed-dt", type=float)
    p.add_argument("--dt-scale", type=float, default=1)
    p.add_argument("--max-steps", type=int, default=2000000)
    p.add_argument("--progress-every", type=int, default=1)
    args = p.parse_args()
    if args.ranks < 1 or args.dt_scale <= 0:
        p.error("Positive ranks and dt-scale required")
    if not (args.ihme_pressure_switch>0 and math.isfinite(args.ihme_pressure_switch)):
        p.error("ihme-pressure-switch must be positive and finite")
    if args.fixed_dt is not None and args.fixed_dt <= 0:
        p.error("fixed-dt must be positive")
    if args.mode != "smoke" and args.integrator != "imex" and args.fixed_dt is None:
        p.error("For explicit reacting RK choose --fixed-dt explicitly; stability must include chemistry")
    binary = (args.build / "reactive_ihme_benchmark").resolve()
    if not binary.is_file():
        p.error(f"Build target reactive_ihme_benchmark first: {binary}")
    data = (args.data or HERE / ("data_smoke" if args.mode == "smoke" else "data")).resolve()
    cases = ("premixed", "detonation") if args.case == "both" else (args.case,)
    for case in cases:
        metadata_file = data / f"{case}.json"
        old_premixed = case == "premixed" and metadata_file.is_file() and json.loads(metadata_file.read_text()).get("comparison_target") != "ihme_published_dg"
        if not metadata_file.is_file() or old_premixed:
            command = [sys.executable, str(HERE / "prepare.py"), "--case", case, "--data", str(data)]
            if args.mode == "smoke":
                command += ["--smoke"]
            subprocess.run(command, check=True)
        meta = json.loads((data / f"{case}.json").read_text())
        if meta.get("mechanism_sha256") != sha(data / "westbrook1982.yaml"):
            p.error(f"Stale {case} reference: regenerate with prepare.py --case {args.case}")
        reference_file = data / ("premixed_step.csv" if case == "premixed" else "detonation_initial.csv")
        if meta.get("reference_sha256") != sha(reference_file):
            p.error(f"Modified {case} reference file: regenerate references")
        if args.mode != "smoke" and (meta["smoke_only"] or not meta["reference_available"]):
            p.error(f"{data} contains smoke data, not validation references; run prepare.py without --smoke")
    config = json.loads((HERE / "cases.json").read_text())
    mechanism = data / "westbrook1982.yaml"
    identity = json.loads((data / "mechanism.json").read_text())
    if sha(mechanism) != identity["yaml_sha256"]:
        p.error("Mechanism has changed since preparation; regenerate references")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (args.output or ROOT / "verification/results" / f"ihme_{args.mode}_{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Freeze every reference with the run, so later preparation cannot change
    # the interpretation of an already completed simulation.
    frozen = output / "references"
    frozen.mkdir()
    for source in data.iterdir():
        if source.is_file() and source.suffix in (".json", ".csv", ".yaml"):
            if source.name == "premixed_reference.csv":
                continue  # Old FreeFlame cache is not part of this comparison.
            shutil.copy2(source, frozen/source.name)
    shutil.copytree(HERE / "paper", output / "paper_reference")
    data = frozen
    mechanism = data / "westbrook1982.yaml"
    manifest = {"mode": args.mode, "smoke_only": args.mode == "smoke", "args": vars(args).copy(),
                "mechanism": identity, "paper": config["paper"], "runs": {},
                "executable_sha256": sha(binary),
                "driver_sha256": sha(HERE / "IhmeBenchmark.cc"),
                "configuration_sha256": sha(HERE / "cases.json")}
    manifest["args"] = {k: str(v) if isinstance(v, Path) else v for k, v in manifest["args"].items()}
    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "DEAL_II_NUM_THREADS"):
        env[key] = "1"
    failed = False
    for case in cases:
        c = config[case]
        mode = c["pilot" if args.mode == "smoke" else args.mode].copy()
        if args.mode == "smoke":
            # Keep the initial shock exactly on a cell face (x=.01 in L=.4).
            cells = 40*max(1, (args.ranks+39)//40) if case == "detonation" else max(16, 2*((args.ranks+1)//2))
            mode.update(cells=cells, degree=2, final_time_s=5*2**-34, dt_max_s=2**-34)
        for option, field in (("cells", "cells"), ("degree", "degree"), ("final_time", "final_time_s"), ("dt_max", "dt_max_s")):
            if getattr(args, option) is not None:
                mode[field] = getattr(args, option)
        if mode["cells"] < args.ranks or mode["cells"] <= 0 or mode["final_time_s"] <= 0:
            p.error("Invalid cells/final time")
        mode["dt_max_s"] *= args.dt_scale
        fixed = args.fixed_dt
        if args.mode == "smoke" and fixed is None:
            fixed = 2**-34
        if fixed is not None:
            fixed *= args.dt_scale
        folder = output / case
        profile = "premixed_step.csv" if case == "premixed" else "detonation_initial.csv"
        command = ["mpirun", "--bind-to", "none", "-np", str(args.ranks), str(binary)]
        options = {"case": case, "mechanism": mechanism, "initial": data / profile, "output": folder,
                   "initialization": args.initialization if case == "premixed" else "shock_step",
                   "cells": mode["cells"], "degree": mode["degree"], "length": c["length_m"],
                   "front-position": c["front_initial_m"], "front-temperature": c.get("front_temperature_K", 400),
                   "final-time": mode["final_time_s"], "cfl": mode["cfl"], "dt-max": mode["dt_max_s"],
                   "time-integrator": args.integrator, "implicit-split": args.implicit_split,
                   "limiter": int(case == "detonation") if args.limiter is None else args.limiter, "max-steps": args.max_steps,
                   "flux":args.flux,"reconstruction":args.reconstruction,"limiter-method":args.limiter_method,
                   "correction":args.correction,"jump-threshold":args.jump_threshold,"ihme-pressure-switch":args.ihme_pressure_switch,
                   "history-dt": mode["final_time_s"]/100, "snapshot-dt": mode["final_time_s"]/4,
                   "progress-every": args.progress_every}
        if fixed is not None:
            options["fixed-dt"] = fixed
        for key, value in options.items():
            command.extend(["--" + key, str(value)])
        if args.initialize_only:
            command.append("--initialize-only")
        run = {"command": command, "settings": mode, "case": c, "data": str(data),
               "reference_metadata": json.loads((data / f"{case}.json").read_text()),
               "initial_sha256": sha(data / profile), "reference_target": "ihme_published_dg",
               "paper_reference_sha256": sha(output / "paper_reference/metadata.json"),
               "returncode": None}
        manifest["runs"][case] = run
        save()
        print("RUN", " ".join(command), flush=True)
        with (output / f"{case}.log").open("w") as log:
            with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line); log.flush()
                run["returncode"] = process.wait()
        save()
        failed |= run["returncode"] != 0
    print("RESULTS", output, flush=True)
    subprocess.run([sys.executable, str(HERE / "analyze.py"), str(output)], check=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
