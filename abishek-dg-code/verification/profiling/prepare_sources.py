"""Generate instrumented copies without editing either solver's production sources."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
ASWIN = ROOT.parent / "aswin-dg-code/dg-dealii-parallel/src/reacting-parallel.cc"
SOURCES = "MPI Mechanism Physics Transport Boundary DGOperator ViscousDG ImplicitSolve SplitOperators Limiter IMEXARK3 LSERK ChemistryTimeStep TimeIntegrator SSPRK3 ChemistryIntegrator IhmeDG IhmeLimiter".split()


def scope(text, function, label, counter=False):
    pattern = r"(\b" + re.escape(function) + r"\s*\([^{};]*?\)\s*(?:const\s*)?\{)"
    addition = f'\n  DG_PROFILE_{"COUNT" if counter else "SCOPE"}("{label}");'
    text, found = re.subn(pattern, lambda match: match[0] + addition, text)
    if found != 1:
        raise ValueError(f"Expected one definition of {function}, found {found}")
    return text


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one profiling anchor: {old!r}")
    return text.replace(old, new)


def expression(text, pattern, label):
    return re.sub(pattern, lambda m: 'dg_profile::measure("' + label + '", [&] { return ' + m[0] + '; })', text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    functions = {
        "Physics": ["primitive", "physical_flux", "numerical_flux", "chemistry"],
        "Transport": ["evaluate"],
        "Mechanism": ["rates"],
        "DGOperator": ["apply_explicit", "apply_chemistry", "enforce_positivity", "add_mass_inverse", "exchange_halos"],
        "ViscousDG": ["apply_diffusion"],
    }
    for name in SOURCES:
        path = ROOT / "source" / (name + ".cc")
        fingerprints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        text = path.read_text()
        owner = "DGOperator" if name == "ViscousDG" else name
        for function in functions.get(name, []):
            text = scope(text, owner + "::" + function, "ours::" + owner + "::" + function)
        if name == "Mechanism":
            for function in ("cp", "h", "entropy"):
                text = scope(text, "Species::" + function, "count::Species::" + function, True)
        if name == "DGOperator":
            text = scope(text, "DGOperator::sample_basis", "count::sample_basis", True)
        if name in ("MPI", "DGOperator"):
            for function in ("MPI_Allreduce", "MPI_Waitall"):
                text = expression(text, function + r"\([^;\n]+\)", function)
        (args.output / (name + ".cc")).write_text('#include "Profile.h"\n' + text)
    runner = ROOT / "verification/aswin/ComparisonRunner.cc"
    fingerprints[str(runner)] = hashlib.sha256(runner.read_bytes()).hexdigest()
    text = once(runner.read_text(), "          for(;retries<16;++retries)",
                '          {\n          dg_profile::Step measured_step(step);\n          DG_PROFILE_SCOPE("Solver::step");\n          for(;retries<16;++retries)')
    text = once(text, "          if(!accepted || !(dt>0)", "          }\n          if(!accepted || !(dt>0)")
    (args.output / "ComparisonRunner.cc").write_text('#include "Profile.h"\n' + text)
    fingerprints[str(ASWIN)] = hashlib.sha256(ASWIN.read_bytes()).hexdigest()
    text = ASWIN.read_text()
    for function in ("aux_calc", "assemble_rhs", "adv_flux_function_local", "dif_flux_function_local", "LFflux", "set_state", "rk_update", "setmassfraczeros", "setmassfracsumunity", "bcs", "comm_init", "comm_wait", "comm_aux_init", "comm_aux_wait"):
        text = scope(text, "ReactingFlow<dim>::" + function, "aswin::" + function)
    for target, label in ((r"gas->setState_UV\([^;\n]+\)", "Cantera::setState_UV"),
                          (r"sol->transport\(\)->viscosity\(\)", "Cantera::viscosity"),
                          (r"sol->transport\(\)->thermalConductivity\(\)", "Cantera::conductivity"),
                          (r"sol->transport\(\)->getMixDiffCoeffs\([^;\n]+\)", "Cantera::diffusivity"),
                          (r"gas->getPartialMolarEnthalpies\([^;\n]+\)", "Cantera::enthalpies"),
                          (r"sol->kinetics\(\)->getNetProductionRates\([^;\n]+\)", "Cantera::rates")):
        text = expression(text, target, label)
    text = expression(text, r"MPI_Waitall\([^;\n]+\)", "MPI_Waitall")
    text = once(text, "for(unsigned int stage=0; stage<rk_stages; ++stage)",
                '{\ndg_profile::Step measured_step(iter);\nDG_PROFILE_SCOPE("Solver::step");\nfor(unsigned int stage=0; stage<rk_stages; ++stage)')
    text = once(text, "time += dt;", "}\ntime += dt;")
    (args.output / "Aswin.cc").write_text('#include "Profile.h"\n' + text)
    (args.output / "sources.json").write_text(json.dumps(fingerprints, indent=2) + "\n")
    print("Generated profiling copies; production sources were not edited")


if __name__ == "__main__":
    main()
