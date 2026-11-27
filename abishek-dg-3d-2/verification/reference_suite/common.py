"""Case files, checked subprocess execution and provenance; no solver algorithms."""
from pathlib import Path
import csv
import hashlib
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("lserk2", "ssprk3", "imex_cd", "imex_c")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_case(path):
    root, stack = {}, []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        section = root
        for name in stack:
            section = section[name]
        if line.startswith("subsection "):
            name = line[len("subsection "):].strip()
            section.setdefault(name, {})
            stack.append(name)
        elif line == "end":
            if not stack:
                raise ValueError("Unmatched end")
            stack.pop()
        elif line.startswith("set ") and "=" in line:
            name, value = line[4:].split("=", 1)
            section[name.strip()] = value.strip()
        else:
            raise ValueError(f"Unsupported parameter syntax: {raw}")
    if stack:
        raise ValueError("Unclosed subsection")
    return root


def write_case(path, case):
    def lines(section, depth):
        result, indent = [], "  " * depth
        for name, value in section.items():
            if isinstance(value, dict):
                result += [f"{indent}subsection {name}"]
                result += lines(value, depth + 1)
                result += [f"{indent}end"]
            else:
                result += [f"{indent}set {name} = {value}"]
        return result
    Path(path).write_text("\n".join(lines(case, 0)) + "\n")


def environment():
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "DEAL_II_NUM_THREADS"):
        env[key] = "1"
    env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    return env


def mpi_binding(ranks, requested):
    if requested not in ('auto', 'none', 'core', 'hwthread'):
        raise ValueError('MPI binding must be auto, none, core or hwthread')
    if requested != 'auto':
        return requested
    try:
        cores = set()
        for cpu in os.sched_getaffinity(0):
            topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            cores.add(((topology/'physical_package_id').read_text().strip(),
                       (topology/'core_id').read_text().strip()))
        # WSL may expose fewer cores than requested ranks. Let the scheduler
        # share SMT threads rather than force an invalid one-rank-per-core map.
        return 'core' if ranks <= len(cores) else 'none'
    except (AttributeError, OSError):
        return 'none'


def launch(binary, case, output, ranks=1, *, bind_to='none'):
    binary, output = Path(binary).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    case.setdefault("Output", {})["directory"] = str(output)
    parameter_file = output / "input.prm"
    write_case(parameter_file, case)
    requested_binding, bind_to = bind_to, mpi_binding(ranks, bind_to)
    command = ['mpirun', '--bind-to', bind_to]
    if bind_to == 'none':
        command.append('--oversubscribe')
    else:
        command += ['--map-by', bind_to]
        if bind_to == 'hwthread':
            command.append('--use-hwthread-cpus')
    command += ['-np', str(ranks), str(binary), str(parameter_file)]
    save(output / "launch.json", dict(command=command, mpi_binding_requested=requested_binding,
                                     mpi_binding_selected=bind_to, binary_sha256=sha(binary),
                                     input_sha256=sha(parameter_file)))
    with (output / "run.log").open("w") as log:
        subprocess.run(command, cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT, check=True)
    status = json.loads((output / "status.json").read_text())
    expected = float(case.get("Time", {}).get("final time", "1e-8"))
    if not status["completed"] or abs(status["time"] - expected) > max(1e-25, 1e-12 * expected):
        raise RuntimeError(f"Run did not reach final time: {output}")
    return status


def rows(path):
    with Path(path).open(newline="") as stream:
        return [{name: float(value) for name, value in row.items()} for row in csv.DictReader(stream)]
