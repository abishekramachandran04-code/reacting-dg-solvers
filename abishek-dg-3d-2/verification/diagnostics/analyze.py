#!/usr/bin/env python3
"""Analyze an existing solver output directory."""
from pathlib import Path
import runpy
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_suite"))
runpy.run_path(str(Path(__file__).resolve().parents[1] / "reference_suite/analyze.py"), run_name="__main__")
