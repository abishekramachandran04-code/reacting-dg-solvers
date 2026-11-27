#!/usr/bin/env python3
"""Entry point for the shared four-method MPI comparison."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[2] / "tests/run_mpi_smoke.py"), run_name="__main__")
