"""Periodic planar PeleC runs using the already built, pinned PMF executable."""
from pathlib import Path
import math
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from cases import P, verified
from common import PELEC_SHA, PHYSICS_SHA, MECHANISM_SHA, launch, read, save, sha, table
from pelec import write_input, extract


def checked_build(path):
    m = read(path)
    for key, value in [("pelec_revision", PELEC_SHA), ("pelephysics_revision", PHYSICS_SHA),
                       ("mechanism_sha256", MECHANISM_SHA), ("binary_sha256", sha(m["binary"]))]:
        if m[key] != value:
            raise ValueError(f"PeleC {key} mismatch in {path}")
    return m


def levels(mode):
    return {"full": (128,256), "pilot": (32,64), "smoke": (16,32)}[mode]


def factory_exit_fault(job, binary):
    """Recognize only a symbolized static destructor fault after the end-of-run report."""
    log = job/"run.log"
    if not log.is_file():
        return False
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size-65536))
        tail = f.read().decode(errors="replace")
    _, end, tail = tail.rpartition("Ending run at ")
    if not end or "Run time w/o init" not in tail or not re.search(r"AMReX \([^\n]+\) finalized",tail):
        return False
    processes = re.findall(r"^(\[[^\]]+\]) \*\*\* Process received signal",tail,re.M)
    if not processes:
        return False
    for proc in processes:
        lines = [line[len(proc):].strip() for line in tail.splitlines() if line.startswith(proc)]
        if "Signal: Segmentation fault (11)" not in lines:
            return False
        match = next((re.fullmatch(r"\[\s*1\] "+re.escape(str(binary))+r"\(\+(0x[\da-fA-F]+)\) \[0x[\da-fA-F]+\]",line)
                      for line in lines if re.match(r"\[\s*1\]",line)), None)
        if not match:
            return False
        name = subprocess.check_output(["addr2line","-C","-f","-e",binary,match[1]],text=True).splitlines()[0]
        if name != "pele::physics::TabulatedFunctionParams::~TabulatedFunctionParams()":
            return False
    return True


def run(folder, cells, mode, ranks, build, *, recover_only=False):
    # Refining space also refines the explicit reference timestep. Use equal
    # transverse/longitudinal dx and output at exact quarter intervals.
    meta = verified(folder)
    end, length = meta["end"], meta["length"]
    dx = length/cells
    dt_limit = min(.20*dx/2500, .08*dx**2/.004)
    steps = 4 * max(1, math.ceil(end/(4*dt_limit)))
    dest = folder/f"pelec_N{cells}"
    inputs = dict(binary_sha=build["binary_sha256"], case=sha(folder/"case.json"),
                  cells=cells, steps=steps, end=end, ranks=ranks, mode=mode)
    done = dest/"reference.json"
    if done.exists():
        previous = read(done)
        if previous["inputs"] != inputs:
            raise ValueError(f"Reference settings changed: {dest}")
        for name, digest in previous["outputs"].items():
            if sha(dest/name) != digest:
                raise ValueError(f"Reference output changed: {dest/name}")
        return
    dest.mkdir(exist_ok=True)
    attempt = 1
    while (dest/f"attempt{attempt}").exists():
        attempt += 1
    with TemporaryDirectory() as temp:
        template = Path(temp)/"inputs"
        write_input(template, folder/"pmf.dat", cells, end, end/steps, max_steps=steps)
        contents = template.read_text()
    # ParmParse picks the last definition. Keep the base PMF settings for
    # pressure, chemistry integrator, SI->CGS profile and mixture transport.
    contents += f"""
geometry.is_periodic = 1 1 1
geometry.prob_hi = {400*dx:.17g} {400*dx:.17g} {100*length:.17g}
pelec.lo_bc = "Interior" "Interior" "Interior"
pelec.hi_bc = "Interior" "Interior" "Interior"
pelec.do_react = {int(meta['reacting'])}
amr.plot_int = {steps//4}
pelec.v = 0
pelec.sum_interval = 1000
"""
    previous = dest/f"attempt{attempt-1}"
    recovered = ((previous/"inputs").is_file() and (previous/"inputs").read_text()==contents
                 and factory_exit_fault(previous,build["binary"]))
    if recovered:
        job = previous
    else:
        if recover_only:
            raise RuntimeError(f"No matching finished shutdown-fault attempt in {dest}")
        job = dest/f"attempt{attempt}"
        job.mkdir()
        (job/"inputs").write_text(contents)
        print(f"PeleC {meta['variant']} N={cells}, {steps} steps; log {job/'run.log'}", flush=True)
        try:
            launch(["mpirun","--bind-to","none","-np",ranks,build["binary"],"inputs"], job/"run.log", cwd=job, echo=False)
        except RuntimeError as exc:
            if not str(exc).startswith("Command failed (139);") or not factory_exit_fault(job,build["binary"]):
                raise
            recovered = True
    if recovered:
        print(f"Verifying all five saved PeleC fields after the factory shutdown fault in {job}",flush=True)
    plots = sorted((p for p in job.glob("plt[0-9]*") if (p/"Header").is_file()),
                   key=lambda p:int(p.name[3:]))
    outputs = {}
    for i in range(5):
        step = i*steps//4
        plot = next((p for p in plots if int(p.name[3:]) == step), None)
        if not plot:
            raise RuntimeError(f"Missing PeleC step {step} in {job}")
        file = dest/f"field_{i}.csv"
        extract(plot, file)
        info = read(file.with_suffix(".json"))
        if info["cells"] != cells or not math.isclose(info["time_s"],end*i/4,rel_tol=0,abs_tol=1e-9*end):
            raise RuntimeError(f"Incorrect grid or output time in {plot}")
        data = table(file)
        Y = np.stack([data[k] for k in data.dtype.names if k.startswith("Y_")])
        if (len(data)!=cells or not np.allclose(data["x"],(np.arange(cells)+.5)*dx,rtol=1e-10,atol=1e-12*length)
            or not all(np.isfinite(data[k]).all() for k in data.dtype.names)
            or any(np.min(data[k])<=0 for k in ("rho","T","p"))
            or Y.min() < -1e-9 or np.max(abs(Y.sum(axis=0)-1)) > 1e-8):
            raise RuntimeError(f"Invalid PeleC profile in {plot}")
        outputs[file.name] = sha(file)
    # PMF samples the same mole-fraction profile at cell midpoints. Check its
    # actual t=0 temperature, velocity, pressure and all species before reuse.
    import cantera as ct
    g = ct.Solution(str(folder/"mechanism.yaml"))
    pmf = np.loadtxt(folder/"pmf.dat", skiprows=2)
    first = table(dest/"field_0.csv")
    x = first["x"]*100
    expected = np.stack([np.interp(x, pmf[:,0], col) for col in pmf[:,4:].T],axis=1)
    expected *= g.molecular_weights
    expected /= expected.sum(axis=1)[:,None]
    errors = dict(T=float(max(abs(first["T"]-np.interp(x,pmf[:,0],pmf[:,1])))),
                  p=float(max(abs(first["p"]-P))), u=float(max(abs(first["u"]))),
                  Y=float(max(np.max(abs(first["Y_"+s]-expected[:,k])) for k,s in enumerate(g.species_names))))
    if errors["T"]>1e-5 or errors["p"]>.01 or errors["Y"]>1e-9 or errors["u"]>1e-10:
        raise RuntimeError(f"PeleC initialization mismatch: {errors}")
    tmp = done.with_suffix(".tmp")
    save(tmp, dict(inputs=inputs, outputs=outputs, initial_errors=errors,
                    attempt=job.name, factory_shutdown_fault=recovered, log_sha256=sha(job/"run.log"),
                    transport="PelePhysics Simple fits and bulk viscosity; DG uses direct Cantera and Stokes stress. Barodiffusion disabled in pinned binary."))
    tmp.replace(done)
