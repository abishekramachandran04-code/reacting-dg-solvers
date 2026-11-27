#!/usr/bin/env python3
"""Run temporal refinements of a supplied case using the four supported methods."""
import argparse
import copy
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_suite"))
from common import ROOT, METHODS, launch, read_case, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/reactive_euler_3d")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--levels", type=int, default=3)
    args = parser.parse_args()
    if args.dt <= 0 or args.levels < 2 or args.ranks < 1:
        parser.error("Positive dt/ranks and at least two levels are required")
    base, jobs = read_case(args.case), []
    for method in METHODS:
        for level in range(args.levels):
            case = copy.deepcopy(base)
            dt = args.dt / 2**level
            case.setdefault("Time", {}).update(integrator=method, dt=str(dt))
            folder = args.output / f"{method}_{level}"
            status = launch(args.binary, case, folder, args.ranks)
            jobs.append(dict(integrator=method, level=level, dt=dt, folder=str(folder.resolve()), **status))
            print(method, level, status["steps"], flush=True)
    save(args.output / "runs.json", jobs)


if __name__ == "__main__":
    main()
