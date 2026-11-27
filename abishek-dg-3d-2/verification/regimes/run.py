#!/usr/bin/env python3
"""Run an explicitly selected case/method/degree matrix; default is smoke only."""
import argparse
import copy
from pathlib import Path
import sys
from cases import CASES, ROOT
sys.path.insert(0, str(ROOT / "verification/reference_suite"))
from common import METHODS, launch, read_case, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="smoke")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--degrees", default="case", help="case or comma-separated polynomial degrees")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/reactive_euler_3d")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases, methods = args.cases.split(","), args.methods.split(",")
    if not set(cases) <= CASES.keys() or not set(methods) <= set(METHODS) or args.ranks < 1:
        parser.error("Unknown case/method or invalid rank count")
    degrees = None if args.degrees == "case" else [int(x) for x in args.degrees.split(",")]
    if degrees is not None and any(p < 0 or p > 6 for p in degrees):
        parser.error("Degrees must be in [0,6]")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "runs.json").exists():
        parser.error("Choose a new output directory; runs.json already exists")
    jobs = []
    for name in cases:
        base = read_case(CASES[name])
        for p in degrees if degrees is not None else [int(base.get("Mesh", {}).get("degree", 1))]:
            for method in methods:
                case = copy.deepcopy(base)
                case.setdefault("Mesh", {})["degree"] = str(p)
                case.setdefault("Time", {})["integrator"] = method
                folder = args.output / f"{name}_p{p}_{method}"
                entry = dict(case=name, degree=p, integrator=method, folder=str(folder.resolve()), state="running")
                jobs.append(entry)
                save(args.output / "runs.json", jobs)
                try:
                    entry.update(launch(args.binary, case, folder, args.ranks), state="complete")
                except Exception as error:
                    entry.update(state="failed", error=str(error))
                save(args.output / "runs.json", jobs)
                print(entry, flush=True)
    if any(j["state"] != "complete" for j in jobs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
