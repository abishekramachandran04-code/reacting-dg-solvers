#!/usr/bin/env python3
"""Degree-zero diagnostics for homogeneous ignition and the premixed flame.

Uses the regular reference executable and prepared baseline data. No new
chemistry, thermodynamics, clipping or flux implementation is introduced.
"""
import argparse
from datetime import datetime
from pathlib import Path
import sys

from common import HERE, ROOT, read, save
import run as reference


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Additional run.py options are accepted, e.g. --mode smoke, "
               "--initialize-only, --ranks 4, --dt-max 1e-10 or --fixed-dt 1e-10. "
               "Default: adaptive LSERK2, 200 us ignition and 10 us flame. "
               "PeleC is not rerun; its reference comparison remains pending.")
    parser.add_argument("--case", choices=["both", "ignition", "flame"], default="both")
    parser.add_argument("--ignition-cells", type=int, default=4)
    parser.add_argument("--flame-cells", type=int, default=256)
    parser.add_argument("--projection", choices=["l2", "nodal"], default="l2")
    parser.add_argument("--output", type=Path)
    args, forwarded = parser.parse_known_args(argv)
    for flag in forwarded:
        if flag.split("=", 1)[0] in ("--degree", "--br2-eta", "--cells"):
            parser.error("This driver fixes p=0 and BR2 eta=2; use --ignition-cells/--flame-cells for the mesh")
    if min(args.ignition_cells, args.flame_cells) < 2:
        parser.error("At least two cells are required")
    output = (args.output or ROOT / "verification/results" /
              f"p0_diagnostics_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases = ["ignition", "flame"] if args.case == "both" else [args.case]
    manifest = {"degree": 0, "br2_eta": 2, "projection": args.projection, "cases": {},
                "note": "Degree-zero diagnostic, not an accuracy pass. Adaptive dt can differ from p>=1. "
                        "Use a common fixed timestep for a controlled degree comparison."}
    failed = False
    for case in cases:
        cells = args.ignition_cells if case == "ignition" else args.flame_cells
        command = ["--data", str(HERE / "data"), *forwarded,
                   "--projection", args.projection,
                   "--case", case, "--degree", "0", "--br2-eta", "2", "--skip-pelec",
                   "--cells", str(cells), "--output", str(output / case)]
        manifest["cases"][case] = {"argv": command, "status": "running"}
        save(output / "p0_manifest.json", manifest)
        try:
            code = reference.main(command)
            failed = failed or bool(code)
            manifest["cases"][case]["status"] = "failed" if code else "completed"
            summary = output / case / "summary.json"
            if summary.is_file(): manifest["cases"][case]["summary"] = read(summary)[case]
        finally:
            save(output / "p0_manifest.json", manifest)
    print("P0 RESULTS", output, flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
