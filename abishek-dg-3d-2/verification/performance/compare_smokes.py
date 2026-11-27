#!/usr/bin/env python3
"""Compare bounded before/after timings and complete nodal fields."""
import argparse
import csv
import json
from pathlib import Path


def compare_fields(before, after):
    with before.open() as a, after.open() as b:
        left, right = csv.DictReader(a), csv.DictReader(b)
        assert left.fieldnames == right.fieldnames
        errors = dict.fromkeys(left.fieldnames, 0.)
        count = 0
        for x, y in zip(left, right, strict=True):
            for key in errors:
                u, v = float(x[key]), float(y[key])
                errors[key] = max(errors[key], abs(u-v)/max(1.,abs(u),abs(v)))
            count += 1
    assert count > 0 and max(errors.values()) < 1e-9, errors
    return dict(nodes=count, max_scaled_difference=max(errors.values()),
        per_column_scaled_difference=errors,
        definition='max |a-b| / max(1,|a|,|b|), all final nodal conservative and derived fields')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before', type=Path, required=True)
    p.add_argument('--after', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    before = json.loads((a.before/'smoke_summary.json').read_text())
    after = json.loads((a.after/'smoke_summary.json').read_text())
    for key in ('cells','degree','properties','gradients','ranks','steps','dt_star'):
        assert before[key] == after[key], key
    for run in (before,after):
        assert run['status']['completed'] and run['status']['steps'] <= 15
        assert run['status']['rejected_steps'] == 0
    report = dict(before=before,after=after,
        warm_step_speedup=before['median_step_seconds']/after['median_step_seconds'],
        limitation='Initial smooth state, <=15 steps; not a long-run speed or DNS-accuracy guarantee.')
    if (a.before/'final.csv').exists() and (a.after/'final.csv').exists():
        report['field_comparison'] = compare_fields(a.before/'final.csv',a.after/'final.csv')
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
