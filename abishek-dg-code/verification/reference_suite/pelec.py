#!/usr/bin/env python3
"""User-run pinned PeleC build, planar PMF input, and CGS -> SI extraction."""
import argparse
from pathlib import Path
import shutil
import subprocess
from datetime import datetime
import numpy as np
from common import HERE, ROOT, PELEC_SHA, PHYSICS_SHA, SPECIES, read, save, sha, launch, csv, check_data

def build(directory, jobs):
    directory=directory.resolve(); source=directory/"PeleC"; binary_dir=directory/"build"
    directory.mkdir(parents=True,exist_ok=True)
    if not source.exists():
        subprocess.run(["git","clone","--filter=blob:none","--no-checkout",
                        "https://github.com/Pele-Suite/PeleC.git",str(source)],check=True)
        subprocess.run(["git","-C",str(source),"checkout","--detach",PELEC_SHA],check=True)
    head=subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
    if head!=PELEC_SHA: raise RuntimeError("Existing PeleC checkout has a different revision; use an empty --directory")
    subprocess.run(["git","-C",str(source),"submodule","update","--init","--recursive","--depth","1"],check=True)
    pp=source/"Submodules/PelePhysics"
    if subprocess.check_output(["git","-C",str(pp),"rev-parse","HEAD"],text=True).strip()!=PHYSICS_SHA:
        raise RuntimeError("Unexpected PelePhysics revision")
    # Explicit reference-only physical-model adjustment. Our transport has
    # mole-fraction diffusion + mass correction, without barodiffusion.
    file=source/"Source/Diffterm.H"
    old="-coef[dComp_rhoD + ns] * (dXdx + (Xface - Yface) * dlnp)"
    new="-coef[dComp_rhoD + ns] * dXdx /* reference_suite: no barodiffusion */"
    text=file.read_text()
    if old in text and text.count(old)==1: file.write_text(text.replace(old,new))
    elif new not in text: raise RuntimeError("PeleC diffusion source no longer matches the audited patch")
    # Configure only this regression problem, not dozens of unrelated cases.
    exec_cmake=source/"Exec/RegTests/CMakeLists.txt"
    minimal="# reference_suite: build only the planar PMF reference\nadd_subdirectory(PMF)\n"
    original=subprocess.check_output(["git","-C",str(source),"show","HEAD:Exec/RegTests/CMakeLists.txt"],text=True)
    if exec_cmake.read_text() not in (original,minimal):
        raise RuntimeError("Refusing to overwrite unrelated PeleC CMake changes; use a new --directory")
    exec_cmake.write_text(minimal)
    root_cmake=source/"CMakeLists.txt"
    root_text=root_cmake.read_text()
    old_tests="\nadd_subdirectory(Tests)"
    new_tests="\nif(BUILD_TESTING)\n  add_subdirectory(Tests)\nendif()"
    if old_tests in root_text: root_cmake.write_text(root_text.replace(old_tests,new_tests))
    elif new_tests not in root_text: raise RuntimeError("Unexpected PeleC test configuration")
    configure=["cmake","-S",source,"-B",binary_dir,"-DCMAKE_BUILD_TYPE=Release",
        "-DPELE_ENABLE_MPI=ON","-DPELE_ENABLE_OPENMP=OFF","-DPELE_ENABLE_PARTICLES=OFF",
        "-DPELE_DIM=3","-DPELE_PRECISION=DOUBLE","-DBUILD_TESTING=OFF",
        "-DPELE_ENABLE_FPE_TRAP_FOR_TESTS=OFF"]
    launch(configure,directory/"configure.log")
    launch(["cmake","--build",binary_dir,"--target","PeleC-PMF",f"-j{jobs}"],directory/"build.log")
    candidates=[p for p in binary_dir.rglob("PeleC-PMF") if p.is_file()]
    if len(candidates)!=1: raise RuntimeError(f"Cannot uniquely locate PeleC-PMF: {candidates}")
    manifest=dict(binary=str(candidates[0]),binary_sha256=sha(candidates[0]),pelec_revision=head,
        pelephysics_revision=PHYSICS_SHA,mechanism_sha256=sha(pp/"Mechanisms/LiDryer/mechanism.yaml"),
        patches={"Source/Diffterm.H":sha(file),"Exec/RegTests/CMakeLists.txt":sha(exec_cmake),"CMakeLists.txt":sha(root_cmake)},
        model_change="Barodiffusion omitted to match our transport; all numerical algorithms remain PeleC's.",
        remaining_model_difference="PelePhysics Simple transport fits vs direct Cantera mixture-averaged coefficients")
    if manifest["mechanism_sha256"]!=sha(HERE/"sources/LiDryer.yaml"):
        raise RuntimeError("PeleC and DG mechanism files differ")
    save(directory/"build.json",manifest)
    print("PELEC READY",directory/"build.json")

def write_input(path, pmf, cells, end, dt, max_steps=2000000):
    # This PMF problem is intrinsically 3D. Uniform 4x4 periodic transverse
    # planes give a planar reference. No AMR, wrinkling or transverse forcing.
    names=" ".join(f"Y({s})" for s in SPECIES)
    path.write_text(f'''# reference_suite planar PMF; CGS spatial/property units, seconds
stop_time = {end:.17g}
max_step = {max_steps}
geometry.is_periodic = 1 1 0
geometry.coord_sys = 0
geometry.prob_lo = 0 0 0
geometry.prob_hi = 0.4 0.4 3.0
amr.n_cell = 4 4 {cells}
amr.max_level = 0
amr.blocking_factor = 4
amr.max_grid_size = 32
pelec.lo_bc = "Interior" "Interior" "Hard"
pelec.hi_bc = "Interior" "Interior" "Hard"
pelec.fixed_dt = {dt:.17g}
pelec.cfl = 0.15
pelec.init_shrink = 1.0
pelec.change_max = 1.0
pelec.dt_cutoff = 1e-20
pelec.v = 1
amr.v = 0
pelec.sum_interval = 100
amr.checkpoint_files_output = 0
amr.plot_files_output = 1
amr.plot_file = plt
amr.plot_int = {max_steps}
amr.derive_plot_vars = pressure z_velocity {names}
pelec.plot_massfrac = 1
pelec.plot_rhoy = 0
prob.pamb = 1013250.0
prob.phi_in = -1
prob.pertmag = 0
prob.standoff = 0
prob.pmf_datafile = "{pmf.resolve()}"
pelec.do_hydro = 1
pelec.do_react = 1
pelec.do_mol = 0
pelec.sdc_iters = 2
pelec.chem_integrator = "ReactorCvode"
cvode.solve_type = "GMRES"
pelec.diffuse_temp = 1
pelec.diffuse_enth = 1
pelec.diffuse_spec = 1
pelec.diffuse_vel = 1
''')

def extract(plot, destination):
    import yt
    yt.set_log_level(40)
    ds=yt.load(str(plot))
    if ds.index.max_level!=0: raise ValueError("Reference extractor expects a uniform level-0 mesh")
    fields={name:kind for kind,name in ds.field_list}
    def get(grid,*names):
        for name in names:
            if name in fields: return np.asarray(grid[fields[name],name].d)
        raise ValueError(f"Missing field {names}; available {sorted(fields)}")
    grid=ds.covering_grid(0,ds.domain_left_edge,ds.domain_dimensions)
    # PeleC/BoxLib raw field values use CGS. Avoid guessing generic yt units.
    rho=get(grid,"density"); vel=get(grid,"z_velocity")*.01
    T=get(grid,"Temp","temperature"); p=get(grid,"pressure")*.1
    Y=[get(grid,f"Y({s})") for s in SPECIES]
    nz=rho.shape[2]; lo=float(ds.domain_left_edge[2].d)*.01
    hi=float(ds.domain_right_edge[2].d)*.01
    x=lo+(np.arange(nz)+.5)*(hi-lo)/nz
    arrays=[rho*1000,vel,T,p,*Y]
    avg=[a.mean(axis=(0,1)) for a in arrays]
    spread={n:float(np.max(np.ptp(a,axis=(0,1)))) for n,a in zip(["rho","u","T","p",*SPECIES],arrays)}
    csv(destination,["x","rho","u","T","p",*["Y_"+s for s in SPECIES]],np.array([x,*avg]).T)
    save(destination.with_suffix(".json"),dict(time_s=float(ds.current_time.d),plot=str(plot.resolve()),
        cells=nz,transverse_max_spread=spread,units="SI; species mass fractions"))

def smoke(build_manifest,data,ranks):
    if ranks<1: raise ValueError("ranks must be positive")
    check_data(data,"flame"); manifest=read(build_manifest)
    if sha(manifest["binary"])!=manifest["binary_sha256"]: raise ValueError("PeleC binary changed")
    if sha(data/"LiDryer.yaml")!=manifest["mechanism_sha256"]: raise ValueError("Mechanisms differ")
    directory=ROOT/"verification/results"/f"pelec_smoke_{datetime.now():%Y%m%d_%H%M%S_%f}"
    directory.mkdir(parents=True)
    write_input(directory/"inputs",data/"flame_pmf.dat",64,5e-11,1e-11,max_steps=5)
    launch(["mpirun","--bind-to","none","-np",ranks,manifest["binary"],"inputs"],directory/"run.log",cwd=directory)
    plots=sorted(p for p in directory.glob("plt[0-9]*") if (p/"Header").is_file())
    if not plots: raise RuntimeError("PeleC smoke wrote no plotfiles")
    extract(plots[-1],directory/"final.csv")
    if abs(read(directory/"final.json")["time_s"]-5e-11)>1e-18: raise RuntimeError("PeleC smoke did not reach five timesteps")
    print("PELEC FIVE-STEP SMOKE COMPLETE",directory)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    b=sub.add_parser("build"); b.add_argument("--directory",type=Path,default=HERE/"external"); b.add_argument("--jobs",type=int,default=2)
    e=sub.add_parser("extract"); e.add_argument("plot",type=Path); e.add_argument("output",type=Path)
    s=sub.add_parser("smoke"); s.add_argument("--build-manifest",type=Path,default=HERE/"external/build.json")
    s.add_argument("--data",type=Path,default=HERE/"data"); s.add_argument("--ranks",type=int,default=4)
    a=p.parse_args()
    if a.command=="build": build(a.directory,a.jobs)
    elif a.command=="extract": extract(a.plot,a.output)
    else: smoke(a.build_manifest,a.data,a.ranks)
