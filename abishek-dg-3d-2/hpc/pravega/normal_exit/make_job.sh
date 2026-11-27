#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TEMPLATE="$HERE/../calibration/jobscript"
grep -q '^# Prepend the same working two-node debug dependency prefix' "$TEMPLATE"
awk '/^# Prepend the same working two-node debug dependency prefix/ {exit} {print}' "$TEMPLATE" |
    sed -e 's/--job-name=tgv-calib/--job-name=tgv-exit/' \
        -e 's/--time=00:20:00/--time=00:05:00/' > "$HERE/jobscript"
cat "$HERE/job_body.sh" >> "$HERE/jobscript"
bash -n "$HERE/jobscript"
grep '^#SBATCH' "$HERE/jobscript"
printf 'Prepared one normal-endpoint check, hard maximum ten solver steps.\n'
