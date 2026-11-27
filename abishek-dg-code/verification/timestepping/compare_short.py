#!/usr/bin/env python3
"""Compare matched five-step timings and all reconstructed DG fields."""
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'diagnostics'))
from full_field import Field,Thermodynamics

def main(output):
    output=Path(output)
    before=json.loads((output/'before/timing.json').read_text())
    after=json.loads((output/'after/timing.json').read_text())
    thermo=Thermodynamics(ROOT/'verification/reference_suite/data/LiDryer.yaml')
    metrics={};lines=['# Matched five-step optimization measurements','',
      'Three repeats per method/state. Timings below are medians of steps 2--5; step 1 is excluded.',
      'All before/after pairs use the same small dt cap, mesh, degree, physics and tolerances.',
      'These short measurements are not full-run speedups. Input/output and process launch are excluded.',
      'Each paired error uses 129 reconstructed points per cell, including both traces.','',
      '| State / method | Integration before → after [ms/step] | Estimate before → after [ms/step] | Combined speedup | Max T difference [K] | Max p difference [Pa] |',
      '|---|---:|---:|---:|---:|---:|']
    failures=[]
    for key,old_runs in before['runs'].items():
        new_runs=after['runs'][key]
        errors={k:0. for k in ['T','p','u','rho','rhoE']+['Y_'+s for s in thermo.names]}
        scaled_error=0.;fit_error=0.
        for old,new in zip(old_runs,new_runs):
            sa=old['status'];sb=new['status']
            if sa['steps']!=5 or sb['steps']!=5 or abs(sa['time_s']-sb['time_s'])>1e-14*sa['time_s']:
                raise RuntimeError('Physical times/step counts differ: '+key)
            A=Field(output/old['directory']/'final.csv',3,thermo)
            B=Field(output/new['directory']/'final.csv',3,thermo)
            a=A.at(np.linspace(0,1,129));b=B.at(np.linspace(0,1,129))
            if not np.array_equal(a['x'],b['x']):raise RuntimeError('Meshes differ')
            fit_error=max(fit_error,A.fit_error,B.fit_error)
            for name in errors:errors[name]=max(errors[name],float(np.max(abs(a[name]-b[name]))))
            # Reconstruct the conserved fields directly; accepted EOS setters
            # cannot conceal a change in source/diffusion discretization.
            Ua=np.einsum('qa,cak->cqk',np.polynomial.legendre.legvander(2*np.linspace(0,1,129)-1,3),A.coeff)
            Ub=np.einsum('qa,cak->cqk',np.polynomial.legendre.legvander(2*np.linspace(0,1,129)-1,3),B.coeff)
            scaled_error=max(scaled_error,float(np.max(abs(Ua-Ub)/np.maximum(1.,np.max(abs(Ua),axis=(0,1))))))
        median=lambda runs,name:float(np.median([entry[name] for entry in runs]))
        old_step=median(old_runs,'steady_integration_ms');new_step=median(new_runs,'steady_integration_ms')
        old_est=median(old_runs,'steady_macro_estimation_ms');new_est=median(new_runs,'steady_macro_estimation_ms')
        speedup=(old_step+old_est)/(new_step+new_est)
        passed=scaled_error<1e-10 and errors['T']<5e-5 and errors['p']<.005
        if not passed:failures.append(key)
        metrics[key]=dict(before_integration_ms=old_step,after_integration_ms=new_step,
            before_estimation_ms=old_est,after_estimation_ms=new_est,combined_speedup=speedup,
            max_differences=errors,max_scaled_conserved_difference=scaled_error,
            max_scaled_polynomial_fit_error=fit_error,passed=passed)
        lines.append(f"| {key} | {old_step:.4g} → {new_step:.4g} | {old_est:.4g} → {new_est:.4g} | {speedup:.3g}× | {errors['T']:.3g} | {errors['p']:.3g} |")
        print(key,'speedup',round(speedup,3),'scaled_U_error',scaled_error,'PASS' if passed else 'FAIL',flush=True)
    (output/'comparison.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    (output/'COMPARISON.md').write_text('\n'.join(lines)+'\n')
    if failures:raise SystemExit('Field comparison failed: '+', '.join(failures))

if __name__=='__main__':main(sys.argv[1])
