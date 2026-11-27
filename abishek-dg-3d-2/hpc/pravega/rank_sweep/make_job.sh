#!/bin/bash
# Prepare only; submission remains a separate user command.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TEMPLATE="$HERE/../calibration/jobscript"
if ! grep -q '^# Prepend the same working two-node debug dependency prefix' "$TEMPLATE"; then
    printf 'The working calibration jobscript marker was not found: %s\n' "$TEMPLATE" >&2
    exit 1
fi
for option in '--nodes=2' '--ntasks-per-node=48' '--partition=debug'; do
    if ! grep -F -- "$option" "$TEMPLATE" >/dev/null; then
        printf 'Expected allocation option missing: %s\n' "$option" >&2
        exit 1
    fi
done
awk '/^# Prepend the same working two-node debug dependency prefix/ {exit} {print}' "$TEMPLATE" |
    sed -e 's/--job-name=tgv-calib/--job-name=tgv-ranks/' \
        -e 's/--time=00:20:00/--time=00:30:00/' > "$HERE/jobscript"
cat "$HERE/job_body.sh" >> "$HERE/jobscript"
bash -n "$HERE/jobscript"
printf 'Prepared rank sweep with allocation settings:\n'
grep '^#SBATCH' "$HERE/jobscript"
printf '\nTwenty sequential solver checks: five cases x four rank counts, ten steps each.\n'
