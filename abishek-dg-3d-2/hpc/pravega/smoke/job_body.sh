# Ten-step SSPRK3 checks. The original dependency setup precedes this body.
set -eu
: "${SLURM_JOB_ID:?Submit this script using sbatch}"
: "${SLURM_NTASKS:?Slurm task count is required}"
ROOT=$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)
BINARY="$ROOT/build-pravega-mpi/reactive_euler_3d"
RUN_ROOT="$ROOT/results/pravega_smoke_$SLURM_JOB_ID"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1
mkdir -p "$RUN_ROOT"
cd "$ROOT"
ldd "$BINARY" > "$RUN_ROOT/libraries.txt" 2>&1
if grep -q 'not found' "$RUN_ROOT/libraries.txt"; then
    cat "$RUN_ROOT/libraries.txt"
    exit 1
fi
for name in low_mach_lf compressible_hllc reacting_aswin reacting_ching; do
    destination="$RUN_ROOT/$name"
    mkdir -p "$destination"
    sed "s|__OUTPUT_DIRECTORY__|$destination|g" \
        "$SLURM_SUBMIT_DIR/$name.prm" > "$destination/input.prm"
    printf '\nStarting %s: 8^3 cells, p=1, ten fixed steps, %s ranks\n' "$name" "$SLURM_NTASKS"
    if mpirun -np "$SLURM_NTASKS" "$BINARY" "$destination/input.prm" > "$destination/run.log" 2>&1; then
        cat "$destination/status.json"
        grep -Eq '"completed":[[:space:]]*true' "$destination/status.json"
        grep -Eq '"steps":[[:space:]]*10[[:space:]]*,' "$destination/status.json"
        cat "$destination/correction_statistics.json"
        head -n 2 "$destination/history.csv"
        tail -n 1 "$destination/history.csv"
    else
        printf '\nFailed case: %s\n' "$name"
        tail -n 80 "$destination/run.log"
        if test -f "$destination/status.json"; then cat "$destination/status.json"; fi
        exit 1
    fi
done
printf '\nAll four ten-step checks completed. Results: %s\n' "$RUN_ROOT"
