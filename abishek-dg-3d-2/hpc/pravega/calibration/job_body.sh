# Prepend the same working two-node debug dependency prefix used by the smoke.
set -eu
: "${SLURM_JOB_ID:?Submit using sbatch}"
: "${SLURM_NTASKS:?Slurm task count is required}"
ROOT=$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)
BINARY="$ROOT/build-pravega-mpi/reactive_euler_3d"
RUN_ROOT="$ROOT/results/pravega_calibration_$SLURM_JOB_ID"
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
failures=0
for name in low_mach_lf low_mach_hllc compressible_hllc reacting_aswin reacting_ching; do
    destination="$RUN_ROOT/$name"
    mkdir -p "$destination"
    sed "s|__OUTPUT_DIRECTORY__|$destination|g" \
        "$SLURM_SUBMIT_DIR/$name.prm" > "$destination/input.prm"
    printf '\nStarting %s: 16^3 cells, p=3, 64^3 scalar DOFs, adaptive, max ten steps, %s ranks\n' "$name" "$SLURM_NTASKS"
    result=0
    if mpirun -np "$SLURM_NTASKS" "$BINARY" "$destination/input.prm" > "$destination/run.log" 2>&1; then
        result=0
    else
        result=$?
    fi
    passed=0
    status="$destination/status.json"
    if test -f "$status"; then
        cat "$status"
        if grep -Eq '"steps":[[:space:]]*10[[:space:]]*,' "$status" && \
           grep -Eq '"rejected_steps":[[:space:]]*0[[:space:]]*,' "$status"; then
            if test "$result" -eq 1 && \
               grep -q 'Maximum step count reached before final time' "$status"; then
                passed=1
                printf 'CALIBRATION PASS: accepted ten steps; intentional step-cap stop before t*=20.\n'
            fi
        fi
    fi
    if test -f "$destination/correction_statistics.json"; then cat "$destination/correction_statistics.json"; fi
    if test -f "$destination/history.csv"; then cat "$destination/history.csv"; fi
    if test "$passed" -ne 1; then
        failures=$((failures+1))
        printf 'CALIBRATION FAILURE: solver exit %s, case %s\n' "$result" "$name"
        tail -n 80 "$destination/run.log"
    fi
done
printf '\nCalibration finished: %s failed cases. Results: %s\n' "$failures" "$RUN_ROOT"
exit "$failures"
