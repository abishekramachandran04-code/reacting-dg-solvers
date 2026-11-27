#!/usr/bin/env python3
"""Frozen linear-acoustic Fourier check of the matched full-mass LF operator."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss


def matrices(p):
    x = np.r_[0., (Legendre.basis(p).deriv().roots()+1)/2, 1.]
    q, w = leggauss(p+2)
    q, w = (q+1)/2, w/2
    polys = [np.poly1d(np.poly(np.delete(x, a))) /
             np.prod(x[a]-np.delete(x, a)) for a in range(p+1)]
    v = np.array([poly(q) for poly in polys]).T
    m = v.T @ np.diag(w) @ v
    d = np.array([np.polyder(poly)(x) for poly in polys]).T
    left, right = np.eye(p+1)[0], np.eye(p+1)[-1]
    return d, np.linalg.solve(m, left), np.linalg.solve(m, right), left, right


def analyze(p, cfl, angles):
    d, lm, lp, em, ep = matrices(p)
    ident = np.eye(p+1)
    i4 = np.eye(4)
    a = []
    for axis in range(3):
        block = np.zeros((4, 4))
        block[0, axis+1] = block[axis+1, 0] = 1
        a.append(block)
    max_gain, worst = 0., None
    for theta in itertools.combinations_with_replacement(np.linspace(0, np.pi, angles), 3):
        op = np.zeros((4*(p+1)**3,)*2, dtype=complex)
        for axis in range(3):
            jl = np.exp(-1j*theta[axis])*ep-em
            jr = np.exp(1j*theta[axis])*em-ep
            conv = -d + .5*np.outer(lm, jl) - .5*np.outer(lp, jr)
            penalty = .5*np.outer(lm, jl) + .5*np.outer(lp, jr)
            conv3 = pen3 = np.array([[1.]])
            for dim in range(3):
                conv3 = np.kron(conv3, conv if dim == axis else ident)
                pen3 = np.kron(pen3, penalty if dim == axis else ident)
            op += np.kron(a[axis], conv3) + np.kron(i4, pen3)
        z = np.linalg.eigvals(op)*cfl/(3*(2*p+1))
        gain = float(np.max(np.abs(1+z+z*z/2+z*z*z/6)))
        if gain > max_gain:
            max_gain, worst = gain, list(theta)
    return dict(degree=p, cfl=cfl, max_ssprk3_amplification=max_gain,
                worst_angles=worst, passes=max_gain <= 1+2e-10,
                scope="Uniform rest state, equal Cartesian spacing, inviscid LF; not a nonlinear guarantee")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfl', type=float, default=.8)
    parser.add_argument('--angles', type=int, default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = [analyze(p, args.cfl, args.angles) for p in (1, 2, 3)]
    text = json.dumps(report, indent=2)+'\n'
    print(text, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    if not all(row['passes'] for row in report):
        raise SystemExit('SSPRK3 stability check failed')
