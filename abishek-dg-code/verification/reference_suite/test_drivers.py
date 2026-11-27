"""Fast checks of the conversion/comparison code; no combustion simulations."""
import tempfile
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import pelec
from analyze import analyze, compare, errors
from common import SPECIES, table, read, save, csv
import run as runner
import run_p0

class DriverChecks(unittest.TestCase):
    def check_timestep_command(self,extra):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); data=root/"data"; data.mkdir()
            build=root/"build"; build.mkdir(); (build/"reactive_reference_benchmark").write_text("test")
            commands=[]
            args=["run.py","--case","ignition","--initialize-only","--data",str(data),
                  "--build",str(build),"--output",str(root/"out")]+extra
            with patch.object(sys,"argv",args), patch.object(runner,"check_data",return_value={"final_time_s":2e-4,"length_m":.001}), \
                 patch.object(runner,"launch",side_effect=lambda cmd,*args,**kw:commands.append(list(map(str,cmd)))), \
                 patch("analyze.analyze"):
                self.assertEqual(runner.main(),0)
            return commands[0],read(root/"out/manifest.json")

    def test_adaptive_default_and_fixed_override(self):
        command,manifest=self.check_timestep_command([])
        self.assertEqual(command[command.index("--dt-mode")+1],"adaptive")
        self.assertNotIn("--fixed-dt",command)
        self.assertEqual(command[command.index("--chemistry-estimator")+1],"cantera_bound")
        self.assertIsNone(manifest["cases"]["ignition"]["dt"])
        command,manifest=self.check_timestep_command(["--fixed-dt","1e-10"])
        self.assertEqual(command[command.index("--dt-mode")+1],"fixed")
        self.assertEqual(float(command[command.index("--fixed-dt")+1]),1e-10)

    def test_degree_zero_and_unchanged_higher_degree_penalty(self):
        for degree,eta in [(0,2.),(1,4.),(2,4.)]:
            command,manifest=self.check_timestep_command(["--degree",str(degree)])
            self.assertEqual(command[command.index("--degree")+1],str(degree))
            self.assertEqual(float(command[command.index("--br2-eta")+1]),eta)
            self.assertEqual(manifest["numerics"]["br2_eta"],eta)

    def test_projection_option_and_default(self):
        for extra,expected in [([],"l2"),(["--projection","l2"],"l2"),(["--projection","nodal"],"nodal")]:
            command,manifest=self.check_timestep_command(extra)
            self.assertEqual(command[command.index("--projection")+1],expected)
            self.assertEqual(manifest["numerics"]["projection"],expected)
            self.assertEqual(manifest["numerics"]["mass"],"exact full")

    def test_p0_forwards_nodal_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(run_p0.reference,"main",return_value=0) as run:
                self.assertEqual(run_p0.main(["--output",str(Path(directory)/"out"),
                    "--case","flame","--projection","nodal"]),0)
            command=run.call_args.args[0]
            self.assertEqual(command[command.index("--projection")+1],"nodal")
            self.assertEqual(command[command.index("--degree")+1],"0")

    def test_report_keeps_projection_and_correction_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); case=root/"flame"; case.mkdir(); refs=root/"references"; refs.mkdir()
            save(root/"manifest.json",{"smoke_only":True,"cases":{"flame":{"status":"completed"}}})
            save(case/"status.json",{"steps":0,"time_s":0,"wall_s":0,"projection":"nodal"})
            names=["x","rho","u","T","p","rhoE","raw_Y_min","invalid"]
            projected=np.array([[0,1,0,300,101325,1000,0,0],[1,1,0,300,101327,1000,0,0]],float)
            corrected=projected.copy(); corrected[1,4]=101326
            csv(case/"initial_uncorrected.csv",names,projected)
            csv(case/"projection_nodes.csv",names,projected)
            for name in ["initial.csv","final.csv"]: csv(case/name,names,corrected)
            csv(case/"history.csv",["time"],[[0]])
            source=projected.copy(); source[:,4]=101325; csv(refs/"flame_initial.csv",names,source)
            report=analyze(root)["flame"]
            self.assertEqual(report["initial_projection_errors"]["p"]["max_abs"],2)
            self.assertEqual(report["projection_node_errors"]["p"]["max_abs"],2)
            self.assertEqual(report["initial_after_correction_errors"]["p"]["max_abs"],1)
            self.assertEqual(report["initial_correction_changes"]["p"]["max_abs"],1)

    def test_p0_wrapper_selects_only_requested_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/"p0"
            with patch.object(run_p0.reference,"main",return_value=0) as run:
                self.assertEqual(run_p0.main(["--output",str(output),"--mode","smoke","--ranks","1"]),0)
            self.assertEqual(run.call_count,2)
            for call,case,cells in zip(run.call_args_list,["ignition","flame"],[4,256]):
                command=call.args[0]
                for key,value in [("--case",case),("--degree","0"),("--br2-eta","2"),("--cells",str(cells)),("--mode","smoke")]:
                    self.assertEqual(command[command.index(key)+1],value)
                self.assertIn("--skip-pelec",command)

    def test_znd_species_columns_and_invalid_points(self):
        names=["x","rho","u","T","p","Y_H2","Y_O2","Y_H2O","Y_OH"]
        actual=np.zeros(4,dtype=[(n,float) for n in names])
        reference=np.zeros(4,dtype=[(n.removeprefix("Y_"),float) for n in names])
        actual["x"]=reference["x"]=np.arange(4)
        actual["Y_OH"]=reference["OH"]=[0,.1,.2,.3]
        actual["T"][1]=np.nan
        metrics=compare(actual,reference)
        self.assertEqual(metrics["Y_OH"]["max_abs"],0)
        self.assertEqual(metrics["T"]["invalid"],1)
        self.assertIsNone(errors(np.array([np.nan]),np.array([1.]))["rms"])

    def test_pele_cgs_conversion_and_planar_reduction(self):
        # Fake a small AMReX dataset at the reader interface. This checks the
        # unit factors and transverse axes independently of real plotfiles.
        shape=(4,4,8)
        arrays={"density":np.full(shape,.001),"z_velocity":np.full(shape,123.),
                "Temp":np.full(shape,350.),"pressure":np.full(shape,1013250.)}
        arrays.update({f"Y({s})":np.full(shape,.1 if s!="N2" else .2) for s in SPECIES})
        class Grid:
            def __getitem__(self,key): return SimpleNamespace(d=arrays[key[1]])
        class Coords:
            def __init__(self,value): self.value=value
            def __getitem__(self,index): return SimpleNamespace(d=self.value[index])
        ds=SimpleNamespace(index=SimpleNamespace(max_level=0),field_list=[("boxlib",k) for k in arrays],
            covering_grid=lambda *args:Grid(),domain_left_edge=Coords([0,0,0]),
            domain_right_edge=Coords([.4,.4,3]),domain_dimensions=shape,current_time=SimpleNamespace(d=1e-5))
        fake=SimpleNamespace(load=lambda path:ds,set_log_level=lambda level:None)
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules",{"yt":fake}):
            output=Path(directory)/"profile.csv"; pelec.extract(Path(directory)/"plt00005",output)
            data=table(output); meta=read(output.with_suffix(".json"))
            np.testing.assert_allclose(data["rho"],1.)
            np.testing.assert_allclose(data["u"],1.23)
            np.testing.assert_allclose(data["p"],101325.)
            np.testing.assert_allclose(data["x"],(np.arange(8)+.5)*.03/8)
            self.assertEqual(meta["time_s"],1e-5)
            self.assertEqual(meta["transverse_max_spread"]["T"],0.)

    def test_pele_input_domain_and_no_perturbation(self):
        with tempfile.TemporaryDirectory() as directory:
            f=Path(directory)/"inputs"
            pelec.write_input(f,Path(directory)/"flame profile.dat",1024,1e-5,1e-9)
            text=f.read_text()
            self.assertIn("prob.pertmag = 0",text)
            self.assertIn("geometry.prob_hi = 0.4 0.4 3.0",text)
            self.assertIn("amr.n_cell = 4 4 1024",text)
            self.assertIn('flame profile.dat"',text)

if __name__=="__main__": unittest.main()
