"""Summarize per-rank wall timers and stage-only Callgrind instruction counts."""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
import statistics
import subprocess


def read_native(directory):
    values = {}
    for path in sorted((directory / "native").glob("rank_*.csv")):
        rank = int(path.stem.split("_")[1])
        with path.open() as stream:
            values[rank] = {row["function"]: {"calls": int(row["calls"]),
                "inclusive": float(row["inclusive_seconds"]), "exclusive": float(row["exclusive_seconds"])}
                for row in csv.DictReader(stream)}
    return values


def read_callgrind(path):
    names, current, callee = {}, "unknown", None
    self_cost, inclusive, calls = collections.Counter(), collections.Counter(), collections.Counter()
    total, totals, trigger, events, positions = 0, None, "", [], 1

    def name(value):
        match = re.match(r"\((\d+)\)(?: (.*))?$", value)
        if not match: return value
        index, text = match.groups()
        if text: names[index] = text
        return names.get(index, "unresolved_" + index)

    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("events:"): events = line.split()[1:]
        elif line.startswith("positions:"): positions = len(line.split()[1:])
        elif line.startswith("desc: Trigger:"): trigger = line.split("Trigger:", 1)[1].strip()
        elif line.startswith("summary:"): total = int(line.split()[1])
        elif line.startswith("totals:"): totals = int(line.split()[1])
        elif line.startswith("fn="): current = name(line[3:]); callee = None
        elif line.startswith("cfn="): callee = name(line[4:])
        elif line.startswith("calls=") and callee: calls[callee] += int(line[6:].split()[0])
        elif line and line[0] in "0123456789+-*":
            tokens = line.split()
            if len(tokens) <= positions or not events: continue
            cost = int(tokens[positions + events.index("Ir")])
            if callee: inclusive[callee] += cost; callee = None
            else: self_cost[current] += cost
    names_to_demangle = list(self_cost.keys() | inclusive.keys() | calls.keys())
    demangled = subprocess.run(["c++filt"], input="\n".join(names_to_demangle) + "\n",
                              text=True, capture_output=True, check=True).stdout.splitlines()
    table = []
    for original, function in zip(names_to_demangle, demangled):
        table.append({"function": function, "self_instructions": self_cost[original],
                      "inclusive_instructions": inclusive[original], "calls": calls[original],
                      "self_percent": 100 * self_cost[original] / total if total else 0})
    return {"path": str(path), "trigger": trigger, "instructions": total, "totals": totals,
            "self_instruction_sum": sum(self_cost.values()),
            "functions": sorted(table, key=lambda row: row["self_instructions"], reverse=True)}


def solver_step_profile(directory):
    # Client-request dumps contain the requested RK window. A termination
    # dump can have a wrapped summary after collection is stopped; choosing
    # the largest summary therefore selects an invalid shutdown profile.
    candidates = [read_callgrind(path) for path in directory.glob("callgrind.*")
                  if path.is_file() and not path.name.endswith(".txt")]
    windows = [profile for profile in candidates
               if profile["trigger"] == "Client Request: solver_steps"]
    if len(windows) != 1:
        raise ValueError(f"Expected one labelled solver-step dump in {directory}, found {len(windows)}")
    profile = windows[0]
    if (profile["instructions"] <= 0 or
            profile["instructions"] != profile["self_instruction_sum"] or
            profile["instructions"] != profile["totals"]):
        raise ValueError("Inconsistent instruction totals in " + profile["path"])
    return profile


def report(output):
    manifest = json.loads((output / "manifest.json").read_text())
    progress = json.loads((output / "progress.json").read_text())
    steps = manifest["measured_steps"]
    result = {"manifest": manifest, "failures": progress["failures"], "solvers": {}}
    grouped = collections.defaultdict(list)
    for run in progress["runs"]: grouped[run["label"]].append(run)
    if manifest["mode"] == "native":
        flat_rows = []
        for label, runs in grouped.items():
            rank_repeats = [read_native(Path(run["directory"])) for run in runs]
            function_names = set().union(*(row.keys() for repeat in rank_repeats for row in repeat.values()))
            functions = []
            for name in function_names:
                entries = [rank.get(name, {"calls": 0, "inclusive": 0, "exclusive": 0})
                           for repeat in rank_repeats for rank in repeat.values()]
                functions.append({"function": name,
                    "calls_per_rank_step": statistics.mean(e["calls"] / steps for e in entries),
                    "inclusive_ms_per_rank_step": statistics.mean(1000 * e["inclusive"] / steps for e in entries),
                    "exclusive_ms_per_rank_step": statistics.mean(1000 * e["exclusive"] / steps for e in entries)})
            roots = [[1000 * rank["Solver::step"]["inclusive"] / steps for rank in repeat.values()]
                     for repeat in rank_repeats]
            data = {"critical_rank_ms_per_step": statistics.median(max(repeat) for repeat in roots),
                    "mean_rank_ms_per_step": statistics.mean(value for repeat in roots for value in repeat),
                    "rank_ms_per_step": {rank: statistics.mean(repeat[rank] for repeat in roots)
                                         for rank in range(manifest["mpi_ranks"])},
                    "functions": sorted(functions, key=lambda row: row["exclusive_ms_per_rank_step"], reverse=True)}
            result["solvers"][label] = data
            for row in data["functions"]: flat_rows.append({"solver": label, **row})
            print(f"NATIVE {label}: critical rank {data['critical_rank_ms_per_step']:.4f} ms/step")
            for row in data["functions"][:9]:
                print(f"  {row['exclusive_ms_per_rank_step']:9.4f} ms self  {row['inclusive_ms_per_rank_step']:9.4f} ms inclusive  {row['function']}")
        with (output / "function_timings.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0])); writer.writeheader(); writer.writerows(flat_rows)
    else:
        for label, runs in grouped.items():
            profiles = []
            for run in runs:
                profile = solver_step_profile(Path(run["directory"]))
                profiles.append(profile)
                subprocess.run(["callgrind_annotate", "--inclusive=no", "--auto=no", "--threshold=99", profile["path"]],
                               stdout=(Path(run["directory"]) / "callgrind_self.txt").open("w"), check=True)
                subprocess.run(["callgrind_annotate", "--inclusive=yes", "--auto=no", "--threshold=99", profile["path"]],
                               stdout=(Path(run["directory"]) / "callgrind_inclusive.txt").open("w"), check=True)
            result["solvers"][label] = {"profile_rank": manifest["profile_rank"], "profiles": profiles}
            for profile in profiles:
                print(f"CALLGRIND {label}: {profile['instructions'] / steps:,.0f} instructions/step, rank {manifest['profile_rank']}")
                for row in profile["functions"][:12]: print(f"  {row['self_percent']:6.2f}% self  {row['function']}")
    (output / "profile_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    report(parser.parse_args().output.resolve())
