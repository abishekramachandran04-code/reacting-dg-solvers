# One ten-step check ending normally, with the same placement as the rank sweep.
set -eu
: "${SLURM_JOB_ID:?Submit using sbatch}"
if test "$SLURM_NTASKS" -ne 96; then exit 1; fi
ROOT=$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)
BINARY="$ROOT/build-pravega-mpi/reactive_euler_3d"
OUT="$ROOT/results/pravega_exit_$SLURM_JOB_ID/low_mach_lf"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1
export I_MPI_JOB_RESPECT_PROCESS_PLACEMENT=off
export I_MPI_PIN=on
export I_MPI_PIN_CELL=core
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=scatter
export I_MPI_PIN_RESPECT_CPUSET=on
export I_MPI_DEBUG=4
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$OUT/allocated_hosts.txt"
NODE_A=$(sed -n '1p' "$OUT/allocated_hosts.txt")
NODE_B=$(sed -n '2p' "$OUT/allocated_hosts.txt")
test -n "$NODE_A" && test -n "$NODE_B"
sed "s|__OUTPUT_DIRECTORY__|$OUT|g" "$SLURM_SUBMIT_DIR/low_mach_lf.prm" > "$OUT/input.prm"
cd "$ROOT"
result=0
if mpirun -np 96 -ppn 48 -hosts "$NODE_A,$NODE_B" "$BINARY" "$OUT/input.prm" > "$OUT/run.log" 2>&1; then
    result=0
else
    result=$?
fi
printf '%s\n' "$result" > "$OUT/exit_code.txt"
printf 'MPI launcher exit code: %s\n' "$result"
if test -f "$OUT/status.json"; then cat "$OUT/status.json"; fi
if test -f "$OUT/history.csv"; then cat "$OUT/history.csv"; fi
if test "$result" -ne 0; then
    tail -n 120 "$OUT/run.log"
    exit "$result"
fi
grep -Eq '"completed":[[:space:]]*true' "$OUT/status.json"
grep -Eq '"steps":[[:space:]]*10[[:space:]]*,' "$OUT/status.json"
grep -Eq '"rejected_steps":[[:space:]]*0[[:space:]]*,' "$OUT/status.json"
grep -Eq '"mpi_ranks":[[:space:]]*96[[:space:]]*,' "$OUT/status.json"
printf '\nNORMAL EXIT CHECK PASS. Results: %s\n' "$OUT"
