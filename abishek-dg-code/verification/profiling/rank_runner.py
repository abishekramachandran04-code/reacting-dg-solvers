"""Run Callgrind on one MPI rank; retain the complete four-rank simulation."""
import argparse
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rank", type=int, required=True)
parser.add_argument("--directory", type=Path, required=True)
parser.add_argument("command", nargs=argparse.REMAINDER)
args = parser.parse_args()
command = args.command[1:] if args.command[:1] == ["--"] else args.command
rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
if rank == args.rank:
    command = ["valgrind", "--tool=callgrind", "--instr-atstart=no",
               "--callgrind-out-file=" + str(args.directory / "callgrind.%p"),
               "--log-file=" + str(args.directory / f"valgrind_rank_{rank}.log"), *command]
else:
    os.environ["DG_PROFILE_MODE"] = "off"
os.execvp(command[0], command)
