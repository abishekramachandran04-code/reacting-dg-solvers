#!/usr/bin/env python3
"""Run supplied Aswin operators on the saved LiDryer case, then compare PeleC.

Problem-data loading and output are adapted in a separate generated copy.
Degree zero adds midpoint quadrature, constant-basis matrices and cell spacing.
The original Aswin source and this project's evolution operators are not edited.
"""
import argparse
from datetime import datetime
import hashlib
import math
from pathlib import Path
import re
import shutil
import time
import cantera as ct
import numpy as np
from common import HERE, ROOT, SPECIES, check_data, csv, launch, read, save, sha, table

SOURCE = ROOT.parent / "aswin-dg-code/dg-dealii-parallel/src/reacting-parallel.cc"
DEFAULT_BUILD = ROOT / "build-aswin-pelec"
DEFAULT_PELEC = ROOT / "verification/results/reference_baseline_20261028_150903_718649/analysis_completed/pelec_recovered_profiles.npz"
DEFAULT_OURS = ROOT / "verification/results/p0_diagnostics_20261031_102601_852124/flame"
# Recovered SI profiles from plt00000 / plt10000 of the saved 1024-cell run.
# The final AMReX Header records t=1e-5. Pin the artifact because NPZ has no time field.
PELEC_PROFILE_SHA256 = "75e08d42c4596305db427bffa57c944e0a2a04c600b4aea9cfea03797daa29ca"

def nodes(degree):
    if degree==0: return np.array([.5])
    if degree==1: return np.array([0.,1.])
    if degree==2: return np.array([0.,.5,1.])
    if degree==3: return np.array([0.,(1-1/math.sqrt(5))/2,(1+1/math.sqrt(5))/2,1.])
    raise ValueError("Supported degrees: 0 (adapter extension), 1, 2 and 3")

def function_span(text, name):
    matches=list(re.finditer(re.escape(f"void ReactingFlow<dim>::{name}")+r'\s*\(',text))
    if len(matches)!=1: raise ValueError(f"Expected exactly one {name} definition")
    start=matches[0].start()
    end=re.search(r"\ntemplate\s*<|\nint main\(",text[start:])
    if end is None: raise ValueError(f"Cannot locate end of {name}")
    return start,start+end.start()

def adapt_source(original):
    changed=original
    for name,signature,fragment in [
        ("initialize","void ReactingFlow<dim>::initialize()","aswin_initial.inc"),
        ("output_results","void ReactingFlow<dim>::output_results(unsigned int iter)","aswin_output.inc")]:
        start,end=function_span(changed,name)
        changed=changed[:start]+signature+"\n{\n"+(HERE/fragment).read_text()+"\n}\n\n"+changed[end:]
    marker="set_nbrs();\nrk_coeffs();"
    if changed.count(marker)!=1: raise ValueError("Unexpected Aswin run entry")
    changed=changed.replace(marker,"std::cout<<std::setprecision(17);\n"+marker)
    # Assert every other method body is byte-identical; run differs only in stdout precision.
    kernels={}
    for name in re.findall(r"void ReactingFlow<dim>::(\w+)\s*\(",original):
        if name in ("initialize","output_results","run"): continue
        a,b=function_span(original,name); c,d=function_span(changed,name)
        if original[a:b]!=changed[c:d]: raise ValueError(f"Numerical method changed: {name}")
        kernels[name]=hashlib.sha256(original[a:b].encode()).hexdigest()
    a,b=function_span(original,"run"); c,d=function_span(changed,"run")
    assert changed[c:d].replace("std::cout<<std::setprecision(17);\n","")==original[a:b]
    return changed,kernels

def extend_p0(text):
    """Constant DG basis on [-1,1]: M=2, D=0; physical inverse mass=1/h.

    Retains native central auxiliary/viscous fluxes, LF, chemistry and BCs.
    The p>=1 branches still use the original rules and handwritten matrices.
    """
    changed,count=re.subn(r'QGaussLobatto<dim>\s+quadrature_formula\(fe->degree\+1\);',
        'Quadrature<dim> quadrature_formula = fe->degree==0 ?\n'
        '  Quadrature<dim>(QGauss<dim>(1)) :\n'
        '  Quadrature<dim>(QGaussLobatto<dim>(fe->degree+1));',text)
    if count!=8: raise ValueError(f'Expected eight native Lobatto rules after input adaptation; found {count}')
    edits=[('dx = x(dg_degree)-x(0);',
            'dx = dg_degree==0 ? length_per_rank/n_cells : x(dg_degree)-x(0);'),
           ('switch(fe->degree)\n{\ncase 1:',
            'switch(fe->degree)\n{\ncase 0:\n'
            'M_inv_matrix = {{0.5}};\ndphi_matrix = {{0.0}};\nweights = {2.0};\nbreak;\ncase 1:')]
    for old,new in edits:
        if changed.count(old)!=1: raise ValueError('Unexpected source layout for p=0 extension')
        changed=changed.replace(old,new)
    extended={}
    for name in re.findall(r'void ReactingFlow<dim>::(\w+)\s*\(',text):
        a,b=function_span(text,name); c,d=function_span(changed,name)
        if text[a:b]!=changed[c:d]:
            extended[name]=dict(before_sha256=hashlib.sha256(text[a:b].encode()).hexdigest(),
                                after_sha256=hashlib.sha256(changed[c:d].encode()).hexdigest())
    return changed,extended

def build(directory,jobs):
    directory=directory.resolve(); directory.mkdir(parents=True,exist_ok=True)
    original=SOURCE.read_text()
    generated,kernels=adapt_source(original)
    generated,extended=extend_p0(generated)
    for name in extended: kernels.pop(name,None)
    target=directory/"adapter/reacting-reference.cc"; target.parent.mkdir(exist_ok=True)
    if not target.exists() or target.read_text()!=generated: target.write_text(generated)
    launch(["cmake","-S",ROOT/"verification/aswin/reference","-B",directory,
        "-DCMAKE_BUILD_TYPE=Release",f"-DASWIN_SOURCE={target}",
        f"-DCANTERA_ROOT={ROOT/'verification/aswin/cantera-install'}"],directory/"configure.log")
    launch(["cmake","--build",directory,"--target","aswin_reference",f"-j{jobs}"],directory/"build.log")
    binary=directory/"aswin_reference"
    save(directory/"adapter.json",dict(binary=str(binary),binary_sha256=sha(binary),
        original_source=str(SOURCE),original_sha256=sha(SOURCE),generated_sha256=sha(target),
        adapter_sha256={f:sha(HERE/f) for f in ["aswin.py","aswin_initial.inc","aswin_output.inc"]},
        unchanged_methods_sha256=kernels,
        p0_extended_methods=extended,
        changes=["Read shared EOS-consistent conservative nodal data and inlet/outlet parameters",
                 "Write unaveraged conservative coefficients at 17 digits",
                 "Print time with 17 digits; numerical time loop unchanged",
                 "Add p=0 midpoint quadrature, reference mass inverse 1/2, zero derivative, reference weight 2, nonzero cell spacing; p>=1 branches retained"]))
    print("ASWIN CASE ADAPTER READY",directory/"adapter.json",flush=True)

def sample_input(data,gas,x):
    fields=table(data/"flame_initial.csv")
    if tuple(fields.dtype.names[5:])!=tuple(gas.species_names): raise ValueError("Species ordering differs")
    Y=np.column_stack([fields[s] for s in gas.species_names])
    X=Y/gas.molecular_weights; X/=X.sum(axis=1)[:,None]
    points=np.atleast_1d(x)
    states=[]; primitive=[]
    for z in points:
        T,p,u=[np.interp(z,fields['x'],fields[f]) for f in ['T','p','u']]
        composition=np.array([np.interp(z,fields['x'],X[:,k]) for k in range(gas.n_species)])
        gas.TPX=T,p,composition
        rho=gas.density
        states.append([rho,rho*u,rho*(gas.int_energy_mass+.5*u*u),*(rho*gas.Y)])
        primitive.append([T,p,u])
    return np.array(states),np.array(primitive)

def write_input(data,directory,cells,degree,ranks,dt,end):
    meta=check_data(data,"flame"); length=meta['length_m']
    if meta.get('smoke_only'): raise ValueError("Use the prepared baseline flame")
    gas=ct.Solution(str(data/'LiDryer.yaml'))
    if gas.species_names!=SPECIES or gas.species_names[-1]!='N2': raise ValueError("Expected LiDryer with dependent nitrogen")
    x=((np.arange(cells)[:,None]+nodes(degree)[None,:])*length/cells).ravel()
    values,primitive=sample_input(data,gas,x)
    inlet,_=sample_input(data,gas,[0]); initial=table(data/'flame_initial.csv')
    rho=inlet[0,0]; Y=inlet[0,3:]/rho
    with (directory/'initial_nodes.dat').open('w') as f:
        f.write(f"reference_nodes_v1 {cells} {degree} {gas.n_species} {length:.17g}\n")
        f.write(' '.join(gas.species_names)+'\n')
        f.write(' '.join(f'{a:.17g}' for a in [rho,inlet[0,1]/rho,initial['T'][0],initial['p'][-1],*Y])+'\n')
        for i,state in enumerate(values):
            f.write(f'{i//(degree+1)} {i%(degree+1)} '+' '.join(f'{a:.17g}' for a in state)+'\n')
    csv(directory/'prescribed_nodes.csv',['cell','node','x','T','p','u'],
        np.column_stack([np.repeat(np.arange(cells),degree+1),np.tile(np.arange(degree+1),cells),x,primitive]))
    shutil.copyfile(data/'LiDryer.yaml',directory/'mechanism.yaml')
    # Native fixed RK2 / case-2 BCs; midpoint constant basis for the p=0 extension.
    inputs=[cells//ranks,degree,2,dt,end,max(1,math.ceil(end/dt)+2),2,length,0,'mechanism.yaml']
    (directory/'input.in').write_text('\n'.join(map(str,inputs))+'\n')
    return meta

def read_nodes(output,iteration,cells,degree,ranks):
    values=np.concatenate([table(output/'aswin/soln'/f'nodes_{iteration}_{r}.csv') for r in range(ranks)])
    values=np.sort(values,order=['cell','node'])
    np.testing.assert_array_equal(values['cell'],np.repeat(np.arange(cells),degree+1))
    np.testing.assert_array_equal(values['node'],np.tile(np.arange(degree+1),cells))
    for field in values.dtype.names:
        if not np.isfinite(values[field]).all(): raise ValueError(f'Nonfinite Aswin {field}')
    return values

def centers(values,gas,cells,degree,length):
    # Evaluate the CONSERVATIVE polynomial at the matching FV cell centers.
    weights=np.array([np.prod([(.5-b)/(a-b) for j,b in enumerate(nodes(degree)) if j!=i]) for i,a in enumerate(nodes(degree))])
    names=['rho','rhou','rhoE',*('rhoY_'+s for s in gas.species_names)]
    U=np.column_stack([values[k].reshape(cells,degree+1)@weights for k in names])
    rows=[]
    for i,state in enumerate(U):
        rho=state[0]; u=state[1]/rho; Y=state[3:]/rho
        if rho<=0 or np.min(Y)<-1e-12 or abs(Y.sum()-1)>1e-10: raise ValueError('Inadmissible reconstructed Aswin state')
        gas.set_unnormalized_mass_fractions(Y)
        gas.UV=state[2]/rho-.5*u*u,1/rho
        rows.append([(i+.5)*length/cells,rho,u,gas.T,gas.P,state[2],*Y])
    return np.array(rows)

def check_saved_references(data,ours,pelec,end):
    meta=check_data(data,'flame')
    if abs(end-1e-5)>1e-16 or abs(meta['length_m']-.03)>1e-15:
        raise ValueError('The saved PeleC reference is for 3 cm and 10 microseconds')
    if sha(pelec)!=PELEC_PROFILE_SHA256:
        raise ValueError('Expected the verified saved PeleC profiles; this file has different contents')
    original_data=DEFAULT_PELEC.parent.parent/'references'
    previous=read(ours/'summary.json')['flame']; pm=read(ours/'manifest.json')
    if not previous['completed'] or previous['projection']!='nodal' or abs(previous['time_s']-end)>1e-15:
        raise ValueError('Expected completed nodal DG comparison at the same final time')
    if pm['cases']['flame']['cells']!=1024 or pm['cases']['flame']['degree']!=0:
        raise ValueError('Expected the saved 1024-cell p=0 DG run')
    for file in ['LiDryer.yaml','flame_initial.csv','flame_pmf.dat']:
        if sha(ours/'references'/file)!=sha(data/file) or sha(original_data/file)!=sha(data/file):
            raise ValueError('Saved reference inputs differ from the requested inputs')
    return previous

def analyze(output):
    output=output.resolve(); m=read(output/'manifest.json'); n=m['cells']; p=m['degree']; ranks=m['ranks']
    gas=ct.Solution(str(output/'references/LiDryer.yaml'))
    names=['x','rho','u','T','p','rhoE',*('Y_'+s for s in gas.species_names)]
    raw0=read_nodes(output,0,n,p,ranks); raw=read_nodes(output,m['steps'],n,p,ranks)
    a=centers(raw,gas,n,p,m['length_m']); initial=centers(raw0,gas,n,p,m['length_m'])
    csv(output/'initial_centers.csv',names,initial); csv(output/'final_centers.csv',names,a)
    a={k:a[:,i] for i,k in enumerate(names)}
    initial={k:initial[:,i] for i,k in enumerate(names)}
    prescribed=table(output/'aswin/prescribed_nodes.csv')
    summary={'mode':m['mode'],'time_s':m['actual_time_s'],'steps':m['steps'],'wall_s':m['wall_s'],
             'aswin_solver_timing_s':np.loadtxt(output/'aswin/wtimes.out').tolist(),
             'initial_node_errors':{k:float(np.max(abs(raw0[k]-prescribed[k]))) for k in ['T','p']},
             'initial_center_pressure_range_Pa':[float(initial['p'].min()),float(initial['p'].max())],
             'final_center_pressure_range_Pa':[float(a['p'].min()),float(a['p'].max())],
             'final_node_pressure_range_Pa':[float(raw['p'].min()),float(raw['p'].max())],
             'final_face_pressure_jump_Pa':float(np.max(abs(raw['p'].reshape(n,p+1)[:-1,-1]-raw['p'].reshape(n,p+1)[1:,0]))),
             'reference_status':'SMOKE ONLY; final times differ from saved reference'}
    if summary['initial_node_errors']['p']>1e-3 or summary['initial_node_errors']['T']>1e-5:
        raise ValueError('Aswin initial node state differs from prescribed data')
    if m['mode']=='baseline':
        # This adapter compares the saved 1024-cell / 10-us reference, not a new PeleC run.
        ref=np.load(output/'references/pelec_profiles.npz')
        np.testing.assert_allclose(a['x'],ref['final_x'],rtol=0,atol=1e-16)
        summary['reference_status']='Compared at matching cell centers; reference is not refinement verified'
        summary['pelec_reference_note']='Final 10-us plotfile was saved before PeleC failed during shutdown; no finer PeleC run completed.'
        fields=['T','p','u','rho','Y_H2','Y_O2','Y_H2O','Y_OH']
        summary['errors_vs_pelec']={}
        for k in fields:
            error=a[k]-ref['final_'+k]
            summary['errors_vs_pelec'][k]={'max_abs':float(np.max(abs(error))),'rms':float(np.sqrt(np.mean(error*error)))}
        summary['initial_errors_vs_pelec']={k:{'max_abs':float(np.max(abs(initial[k]-ref['initial_'+k]))),
            'rms':float(np.sqrt(np.mean((initial[k]-ref['initial_'+k])**2)))} for k in fields}
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ours=table(output/'references/our_final.csv'); ours=ours[np.isclose(ours['xi'],.5)]
        np.testing.assert_allclose(a['x'],ours['x'],rtol=0,atol=1e-16)
        summary['our_errors_vs_pelec']={k:{'max_abs':float(np.max(abs(ours[k]-ref['final_'+k]))),
            'rms':float(np.sqrt(np.mean((ours[k]-ref['final_'+k])**2)))} for k in fields}
        fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
        for ax,k in zip(axes.flat,['T','p','u','Y_OH']):
            offset=101325 if k=='p' else 0
            ax.plot(a['x']*1e3,ref['final_'+k]-offset,'k',label='PeleC, 1024 cells')
            ax.plot(a['x']*1e3,ours[k]-offset,label='Our p=0, nodal, HLLC/BR2')
            ax.plot(a['x']*1e3,a[k]-offset,label=f'Aswin p={p}, LF/native diffusion')
            ax.set(xlabel='x [mm]',ylabel='p - 101325 Pa [Pa]' if k=='p' else k)
            if k!='u': ax.set_xlim(14,18 if k=='Y_OH' else 17)
            ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.suptitle('10 us: matching 1024-cell centers; '+('both p=0, different schemes' if p==0 else 'different DG degrees and schemes'))
        fig.savefig(output/'comparison.png',dpi=170); plt.close(fig)
        our0=table(output/'references/our_initial.csv'); our0=our0[np.isclose(our0['xi'],.5)]
        np.testing.assert_allclose(a['x'],our0['x'],rtol=0,atol=1e-16)
        fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
        for column,(label,values,trace,our) in enumerate([('initial',initial,raw0,our0),('final',a,raw,ours)]):
            for row in [0,1]:
                ax=axes[row,column]
                ax.plot(ref[label+'_x']*1e3,ref[label+'_p']-101325,'k',label='PeleC cell values')
                ax.plot(our['x']*1e3,our['p']-101325,label='Our p=0 cell values')
                if row==0: ax.plot(values['x']*1e3,values['p']-101325,label='Aswin reconstructed cell centers')
                else: ax.plot(trace['x']*1e3,trace['p']-101325,label='Aswin support nodes (both traces)')
                ax.set(xlabel='x [mm]',ylabel='p - 101325 [Pa]',title=label,xlim=(14,17))
                ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.suptitle('Projection versus evolution: pressure at cell centers and support nodes')
        fig.savefig(output/'pressure_projection.png',dpi=170); plt.close(fig)
    save(output/'summary.json',summary)
    text=['# Aswin / our DG / PeleC comparison','',summary['reference_status'], '',
          f"Aswin p={p}, {n} cells, {ranks} MPI ranks, {m['steps']} steps, t={m['actual_time_s']:.10g} s, wall={m['wall_s']:.3f} s.",'',
          f"Initial node pressure error: {summary['initial_node_errors']['p']:.9g} Pa. Initial reconstructed cell-center pressure range: {summary['initial_center_pressure_range_Pa']} Pa. Flat nodal pressure does not guarantee flat pressure between nodes of a conservative polynomial.",'',
          'Aswin LF, auxiliary-gradient viscous flux, RK2 and species correction retained. Mass/quadrature use the p=0 constant-basis extension or native p>=1 GLL rules. Same LiDryer mechanism and lab-frame input profile. Native strong inlet / pressure outlet differs from the prescribed-reservoir boundaries in our/PeleC case. At p=0 those strong conditions overwrite the first and last cells. Native Aswin diffusion does not explicitly apply our species mass-flux correction; PeleC transport uses fitted coefficients. This is an implementation comparison, not an isolated numerical-method experiment.','']
    if 'errors_vs_pelec' in summary:
        text+=[summary['pelec_reference_note'],'',
               'Wall times are recorded, but degree, timestep count and output cadence differ; this run is not a controlled speed benchmark.','']
        text+=['| Maximum matched-cell error | Our p=0 | Aswin |','|---|---:|---:|']
        for k,e in summary['errors_vs_pelec'].items(): text.append(f"| {k} | {summary['our_errors_vs_pelec'][k]['max_abs']:.9g} | {e['max_abs']:.9g} |")
    (output/'REPORT.md').write_text('\n'.join(text)+'\n')
    print('ASWIN RESULTS',output,flush=True)
    return summary

def run(args):
    buildmeta=read(args.build.resolve()/'adapter.json'); binary=Path(buildmeta['binary'])
    if sha(binary)!=buildmeta['binary_sha256'] or sha(SOURCE)!=buildmeta['original_sha256']:
        raise ValueError('Aswin source/binary changed; rebuild the separate adapter')
    for file,digest in buildmeta['adapter_sha256'].items():
        if sha(HERE/file)!=digest: raise ValueError('Adapter changed; rerun the build command')
    if args.ranks<2 or args.cells<args.ranks or args.cells%args.ranks: raise ValueError('Use at least two ranks and a global cell count divisible by ranks')
    if args.degree==0 and args.cells<2*args.ranks:
        raise ValueError('Aswin p=0 pressure outlet needs at least two local cells per rank')
    if not math.isfinite(args.dt) or args.dt<=0: raise ValueError('dt must be positive and finite')
    if args.mode=='baseline' and args.cells!=1024: raise ValueError('The saved PeleC comparison uses 1024 cells')
    out=(args.output or ROOT/'verification/results'/f'aswin_pelec_{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    out.mkdir(parents=True,exist_ok=False); data=out/'references'; shutil.copytree(HERE/'data',data)
    m=check_data(data,'flame'); end=sum([args.dt]*5) if args.mode=='smoke' else m['final_time_s']
    if args.mode=='baseline':
        previous=check_saved_references(data,args.ours,args.pelec,end)
        shutil.copyfile(args.pelec,data/'pelec_profiles.npz')
        shutil.copyfile(args.ours/'flame/final.csv',data/'our_final.csv')
        shutil.copyfile(args.ours/'flame/initial.csv',data/'our_initial.csv')
        save(data/'our_summary.json',previous)
    case=out/'aswin'; (case/'soln').mkdir(parents=True)
    write_input(data,case,args.cells,args.degree,args.ranks,args.dt,end)
    manifest=dict(mode=args.mode,cells=args.cells,degree=args.degree,ranks=args.ranks,dt=args.dt,
        requested_time_s=end,length_m=m['length_m'],build=buildmeta,inputs=m['files'],
        saved_pelec=str(args.pelec),saved_ours=str(args.ours),status='running')
    if args.mode=='baseline': manifest['saved_reference_sha256']={f:sha(data/f) for f in ['pelec_profiles.npz','our_final.csv','our_initial.csv']}
    save(out/'manifest.json',manifest)
    try:
        start=time.monotonic()
        launch(['mpirun','--bind-to','none','-np',args.ranks,binary],case/'run.log',cwd=case)
        manifest['wall_s']=time.monotonic()-start
        steps=re.findall(r'iter:\s*(\d+), time:\s*([\deE+.-]+)',(case/'run.log').read_text())
        if not steps: raise ValueError('No completed timesteps reported')
        manifest['steps']=int(steps[-1][0]); manifest['actual_time_s']=float(steps[-1][1])
        if abs(manifest['actual_time_s']-end)>max(1e-18,end*1e-12): raise ValueError('Final time differs from comparison time')
        if args.mode=='smoke' and manifest['steps']!=5: raise ValueError('Smoke must execute exactly five steps')
        manifest['status']='completed'; save(out/'manifest.json',manifest)
        analyze(out)
    except BaseException as exc:
        manifest['status']='failed'; manifest['error']=str(exc); save(out/'manifest.json',manifest)
        raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build'); b.add_argument('--build',type=Path,default=DEFAULT_BUILD); b.add_argument('--jobs',type=int,default=2)
    r=sub.add_parser('run'); r.add_argument('--build',type=Path,default=DEFAULT_BUILD)
    r.add_argument('--mode',choices=['smoke','baseline'],default='baseline')
    r.add_argument('--degree',type=int,choices=[0,1,2,3],default=1); r.add_argument('--cells',type=int,default=1024)
    r.add_argument('--ranks',type=int,default=4); r.add_argument('--dt',type=float,default=1e-9)
    r.add_argument('--output',type=Path); r.add_argument('--pelec',type=Path,default=DEFAULT_PELEC)
    r.add_argument('--ours',type=Path,default=DEFAULT_OURS)
    a=sub.add_parser('analyze'); a.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.command=='build': build(args.build,args.jobs)
    elif args.command=='run': run(args)
    else: analyze(args.output)

if __name__=='__main__': main()
