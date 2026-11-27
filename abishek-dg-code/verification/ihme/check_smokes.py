#!/usr/bin/env python3
"""Compare existing one/four-rank five-step results; does not run a simulation."""
import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("one_rank", type=Path)
p.add_argument("four_rank", type=Path)
args = p.parse_args()
results = {}
for case in ("premixed", "detonation"):
    a = np.genfromtxt(args.one_rank/case/"final.csv", delimiter=",", names=True)
    b = np.genfromtxt(args.four_rank/case/"final.csv", delimiter=",", names=True)
    if a.shape != b.shape or a.dtype.names != b.dtype.names:
        raise SystemExit(f"{case}: incompatible diagnostic grids")
    worst = 0.0
    for column in a.dtype.names:
        av, bv = a[column], b[column]
        if not np.array_equal(np.isfinite(av), np.isfinite(bv)):
            raise SystemExit(f"{case}: rank-dependent invalid samples in {column}")
        finite = np.isfinite(av)
        error = float(np.max(np.abs(av[finite]-bv[finite])/np.maximum(1,np.maximum(np.abs(av[finite]),np.abs(bv[finite]))))) if finite.any() else 0
        worst = max(worst, error)
    if worst > 1e-9:
        raise SystemExit(f"{case}: rank comparison FAILED {worst:.3e}")
    results[case] = {"max_scaled_difference": worst, "tolerance": 1e-9, "rank_equivalence": "PASS"}
    print(case, "rank-equivalence PASS", f"max scaled difference={worst:.3e}")
print(json.dumps(results, indent=2))
