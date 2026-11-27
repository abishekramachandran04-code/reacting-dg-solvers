#!/usr/bin/env python3
"""Analyze each completed selected run and collect solver cost and balances."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_suite"))
from common import save
from analyze import analyze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    runs = json.loads((args.folder / "runs.json").read_text())
    report = []
    for run in runs:
        entry = dict(run)
        if run["state"] == "complete":
            entry["analysis"] = analyze(run["folder"])
        report.append(entry)
    save(args.folder / "report.json", report)
    print(json.dumps(report, indent=2))
