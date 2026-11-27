#!/usr/bin/env python3
"""Run a chosen parameter file, with an optional integrator/rank override."""
import argparse
from pathlib import Path
from common import ROOT, METHODS, launch, read_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/reactive_euler_3d")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--integrator", choices=METHODS)
    args = parser.parse_args()
    case = read_case(args.case)
    if args.integrator:
        case.setdefault("Time", {})["integrator"] = args.integrator
    if args.ranks < 1:
        parser.error("--ranks must be positive")
    print(launch(args.binary, case, args.output, args.ranks))


if __name__ == "__main__":
    main()
