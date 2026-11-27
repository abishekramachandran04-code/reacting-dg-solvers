#!/usr/bin/env python3
"""Compare all four integrators across 1, 2 and 4 MPI ranks."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification/reference_suite"))
from common import ROOT, METHODS, launch, read_case, rows, save
from analyze import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/reactive_euler_3d")
    parser.add_argument("--output", type=Path, default=ROOT / "build/mpi_smoke")
    parser.add_argument('--gradients',choices=('conservative_chain_rule','nodal_primitive'),default='conservative_chain_rule')
    parser.add_argument('--reacting',choices=('true','false'),default='true')
    parser.add_argument('--fluid-gauss-points',type=int,default=0)
    parser.add_argument('--chemistry-gauss-points',type=int,default=0)
    args = parser.parse_args()
    result = []
    for method in METHODS:
        reference = None
        for ranks in (1, 2, 4):
            case = read_case(ROOT / "cases/smoke.prm")
            case["Time"]["integrator"] = method
            case.setdefault('Numerics',{})['viscous gradients']=args.gradients
            if args.fluid_gauss_points:
                case['Numerics'].update(**{'fluid quadrature':'gauss',
                    'fluid gauss points':str(args.fluid_gauss_points)})
            case['Numerics'].update(**{'chemistry quadrature':'gauss',
                'chemistry gauss points':str(args.chemistry_gauss_points)})
            case['Physics']['reacting']=args.reacting
            folder = args.output / f"{method}_{ranks}"
            launch(args.binary, case, folder, ranks)
            analyze(folder)
            state = rows(folder / "final.csv")
            if reference is None:
                reference = state
            if len(state) != len(reference):
                raise AssertionError("MPI output lengths differ")
            error = max(abs(a[k]-b[k])/max(1., abs(a[k]), abs(b[k]))
                        for a, b in zip(state, reference) for k in a)
            if error > 2e-9:
                raise AssertionError(f"MPI mismatch {method}, {ranks} ranks: {error}")
            result.append(dict(integrator=method, ranks=ranks,viscous_gradients=args.gradients,
                               fluid_gauss_points=args.fluid_gauss_points,
                               chemistry_gauss_points=args.chemistry_gauss_points,
                               reacting=args.reacting=='true',max_scaled_error=error))
            print(result[-1], flush=True)
    save(args.output / "comparison.json", result)


if __name__ == "__main__":
    main()
