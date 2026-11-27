"""Shared files, provenance and subprocess helpers; no solver algorithms."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PELEC_SHA = "949e2bb67386bf4b16324b06555e303ff411e179"
PHYSICS_SHA = "6e8026fc6ed121c07e32c9d3fe1d1c919bafc64b"
MECHANISM_SHA = "d0f5a97e56a52ef70af0bab90d98df01fc6034b5ac384747594fa2255ac62cb7"
SPECIES = ["H2", "O2", "H2O", "H", "O", "OH", "HO2", "H2O2", "N2"]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

def read(path):
    return json.loads(Path(path).read_text())

def csv(path, names, rows):
    np.savetxt(path, np.asarray(rows), delimiter=",", header=",".join(names), comments="", fmt="%.17g")

def table(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, deletechars=""))

def environment():
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "DEAL_II_NUM_THREADS"):
        env[name] = "1"
    return env

def launch(cmd, log, cwd=None, echo=True):
    print("RUN", " ".join(map(str, cmd)), flush=True)
    with Path(log).open("w") as stream:
        with subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=environment(), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    stream.write(line); stream.flush()
                    if echo: print(line, end="", flush=True)
                code = proc.wait()
            except BaseException:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                raise
    if code:
        raise RuntimeError(f"Command failed ({code}); see {log}")

def check_data(data, case):
    meta = read(data / f"{case}.json")
    for file, digest in meta["files"].items():
        if sha(data / file) != digest:
            raise ValueError(f"Reference changed: {file}; regenerate preparation data")
    return meta
