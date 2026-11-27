# Prepend the working two-node debug dependency prefix to this body.
set -eu
: "${SLURM_JOB_ID:?Submit using sbatch}"
: "${SLURM_NTASKS:?Slurm task count is required}"
if test "$SLURM_NTASKS" -ne 96; then
    printf 'This study requires a two-node, 96-core allocation.\n'
    exit 1
fi
ROOT=$(cd "$SLURM_SUBMIT_DIR/../../.." && pwd)
BINARY="$ROOT/build-pravega-mpi/reactive_euler_3d"
RUN_ROOT="$ROOT/results/pravega_ranks_$SLURM_JOB_ID"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1
# Intel MPI otherwise ignores -ppn in favor of Slurm's 48 tasks per node.
export I_MPI_JOB_RESPECT_PROCESS_PLACEMENT=off
export I_MPI_PIN=on
export I_MPI_PIN_CELL=core
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=scatter
export I_MPI_PIN_RESPECT_CPUSET=on
export I_MPI_DEBUG=4
mkdir -p "$RUN_ROOT"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$RUN_ROOT/allocated_hosts.txt"
NODE_A=$(sed -n '1p' "$RUN_ROOT/allocated_hosts.txt")
NODE_B=$(sed -n '2p' "$RUN_ROOT/allocated_hosts.txt")
if test -z "$NODE_A" || test -z "$NODE_B"; then
    printf 'Expected two allocated nodes.\n'
    exit 1
fi
cp "$SLURM_SUBMIT_DIR/sweep_manifest.json" "$RUN_ROOT/"
cp "$SLURM_SUBMIT_DIR/summarize.py" "$RUN_ROOT/"
sha256sum "$BINARY" > "$RUN_ROOT/binary_sha256.txt"
printf 'Allocated 96 cores on %s and %s; active ranks vary independently.\n' "$NODE_A" "$NODE_B"
printf 'Pinning: one physical core domain per rank, scatter, respecting Slurm CPU masks.\n'
cd "$ROOT"
ldd "$BINARY" > "$RUN_ROOT/libraries.txt" 2>&1
if grep -q 'not found' "$RUN_ROOT/libraries.txt"; then
    cat "$RUN_ROOT/libraries.txt"
    exit 1
fi
failures=0
for name in low_mach_lf low_mach_hllc compressible_hllc reacting_aswin reacting_ching; do
    for ranks in 12 24 48 96; do
        hosts="$NODE_A"
        per_node="$ranks"
        if test "$ranks" -eq 96; then
            hosts="$NODE_A,$NODE_B"
            per_node=48
        fi
        destination="$RUN_ROOT/r$ranks/$name"
        mkdir -p "$destination"
        sed "s|__OUTPUT_DIRECTORY__|$destination|g" \
            "$SLURM_SUBMIT_DIR/$name.prm" > "$destination/input.prm"
        sha256sum "$destination/input.prm" > "$destination/input_sha256.txt"
        printf '%s\n' "mpirun -np $ranks -ppn $per_node -hosts $hosts $BINARY $destination/input.prm" \
            > "$destination/launch.txt"
        printf '\nStarting %s: %s active ranks, %s per node, hosts=%s, max ten steps\n' \
            "$name" "$ranks" "$per_node" "$hosts"
        result=0
        if mpirun -np "$ranks" -ppn "$per_node" -hosts "$hosts" \
            "$BINARY" "$destination/input.prm" > "$destination/run.log" 2>&1; then
            result=0
        else
            result=$?
        fi
        printf '%s\n' "$result" > "$destination/exit_code.txt"
        passed=0
        status="$destination/status.json"
        if test -f "$status"; then
            cat "$status"
            if grep -Eq '"steps":[[:space:]]*10[[:space:]]*,' "$status" && \
               grep -Eq '"rejected_steps":[[:space:]]*0[[:space:]]*,' "$status" && \
               grep -Eq "\"mpi_ranks\":[[:space:]]*$ranks[[:space:]]*," "$status" && \
               grep -Eq '"completed":[[:space:]]*false' "$status"; then
                if test "$result" -eq 1 && \
                   grep -q 'Maximum step count reached before final time' "$status"; then
                    passed=1
                    printf 'RANK CHECK PASS: ten accepted steps, intentional cap stop.\n'
                fi
            fi
        fi
        if test "$passed" -ne 1; then
            failures=$((failures+1))
            printf 'RANK CHECK FAILURE: %s at %s ranks, exit=%s\n' "$name" "$ranks" "$result"
            tail -n 60 "$destination/run.log"
        fi
    done
done
# Python is optional for launching; solver checks do not depend on Python packages.
if command -v python3 >/dev/null 2>&1; then
    if python3 "$SLURM_SUBMIT_DIR/summarize.py" "$RUN_ROOT"; then
        printf 'Timing and consistency summary written.\n'
    else
        failures=$((failures+1))
        printf 'Summary requires attention; raw histories and logs are retained.\n'
    fi
else
    printf 'python3 unavailable; download results and run the bundled summarize.py locally.\n'
fi
printf '\nRank sweep finished: %s failed checks. Results: %s\n' "$failures" "$RUN_ROOT"
exit "$failures"
