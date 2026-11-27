#!/usr/bin/env python3
"""Run a chosen case and validate its physical fields, inventories and VTU output."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_suite"))
from common import ROOT, launch, read_case
from analyze import analyze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/reactive_euler_3d")
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    launch(args.binary, read_case(args.case), args.output, args.ranks)
    print(analyze(args.output))
