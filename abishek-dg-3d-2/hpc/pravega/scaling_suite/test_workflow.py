"""Offline workflow checks; subprocesses/MPI execution are mocked."""
import argparse
import contextlib
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('scaling_workflow',Path(__file__).with_name('workflow.py'))
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)

PREFIX=['#!/bin/sh','#SBATCH --job-name=tgv-calib # Job name',
        '#SBATCH --ntasks-per-node=48','#SBATCH --nodes=2',
        '#SBATCH --time=00:20:00 # Time limit','#SBATCH --partition=debug',
        '#SBATCH -o console-%j.out','echo dependency-setup']


def prefix_file(root):
    path=root/'template'
    path.write_text('\n'.join(PREFIX+['# Prepend the same working two-node debug dependency prefix',
                                     'echo OLD-BODY-MUST-NOT-BE-COPIED'])+'\n')
    return path


def fake_rows(steps,dt):
    values=[]
    for step in range(steps+1):
        values.append(dict(step=step,time=step*dt,dt=dt if step else 0,
            time_star=step*dt,dt_star=dt if step else 0,
            wall_seconds=100+2*step if step else 0,step_seconds=1.5 if step else 0,
            T_min=350.,T_max=351.,integral_rho=1.,integral_rhoE=-10.,integral_rhoY_O2=.2,
            dt_advection=2*dt,dt_diffusion=2*dt,dt_combined=dt,
            newton_iterations=0,gmres_iterations=0,jacobian_products=0,preconditioner_builds=0))
    return values


class WorkflowTests(unittest.TestCase):
    def test_meshes_quadrature_methods_and_reference_metadata(self):
        for dofs,expected in ((64,(32,21,16)),(128,(64,43,32)),(256,(128,85,64))):
            for degree,n in zip((1,2,3),expected):
                for name in w.CASES:
                    case,plan=w.get_case(dofs,degree,name)
                    self.assertEqual(case['Mesh']['cells'],','.join([str(n)]*3))
                    self.assertEqual(plan['actual_dofs_per_axis'],n*(degree+1))
                    self.assertEqual(case['Numerics']['fluid gauss points'],str(w.FLUID[degree]))
                    self.assertEqual(case['Numerics']['chemistry gauss points'],str(degree+1))
                    self.assertEqual(case['Time']['max steps'],'10')
                    self.assertEqual(case['Time']['max retries'],'0')
                    self.assertEqual(case['Time']['dt'],'0')
                    self.assertEqual(plan['reference_reynolds'],1600.)
                    self.assertGreater(plan['reference_mach'],0)
                    self.assertEqual(case['Numerics']['correction'],'ching' if name=='reacting_ching' else 'aswin')

    def test_queue_boundaries(self):
        for ranks in (96,192,384,768,1056):self.assertEqual(w.queue_for(ranks),'small')
        for ranks in (1104,1536,3072,8160):self.assertEqual(w.queue_for(ranks),'medium')
        for ranks in (12,48,100,8208):
            with self.assertRaises(ValueError):w.queue_for(ranks)

    def test_prefix_and_medium_job_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            prefix=w.dependency_prefix(prefix_file(root))
            folder=root/'job'
            spec=dict(mode='scale',dofs=256,ranks=3072,partition='medium',walltime='03:00:00')
            w.write_job(folder,spec,prefix)
            text=(folder/'jobscript').read_text()
            self.assertIn('--nodes=64',text)
            self.assertIn('--partition=medium',text)
            self.assertIn('--ntasks-per-node=48',text)
            self.assertIn('echo dependency-setup',text)
            self.assertNotIn('OLD-BODY',text)
            self.assertEqual(text.count(' execute --spec '),1)

    def test_prepare_12_jobs_without_submission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            args=argparse.Namespace(output=root/'suite',template=prefix_file(root),
                dofs=[64,128,256],degrees=[1,2,3],ranks=None)
            with patch.object(w.subprocess,'run') as run,patch.object(w.subprocess,'check_output') as command:
                with contextlib.redirect_stdout(io.StringIO()):w.prepare(args)
                run.assert_not_called();command.assert_not_called()
            manifest=json.loads((args.output/'suite.json').read_text())
            self.assertEqual(len(manifest['jobs']),12)
            self.assertEqual(sum(job['partition']=='medium' for job in manifest['jobs']),3)
            with self.assertRaises(ValueError):w.prepare(args)

    def test_debug_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            spec=dict(mode='scale',dofs=128,ranks=528,partition='debug',walltime='01:00:00')
            w.write_job(root/'valid',spec,PREFIX)
            text=(root/'valid/jobscript').read_text()
            self.assertIn('--nodes=11',text)
            self.assertIn('--partition=debug',text)
            for change in (dict(ranks=576),dict(ranks=100),dict(walltime='01:00:01')):
                invalid=dict(spec,**change)
                with self.assertRaises(ValueError):w.write_job(root/'invalid',invalid,PREFIX)

    def test_prepare_only_lf_128_in_debug(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            args=argparse.Namespace(output=root/'suite',template=prefix_file(root),
                dofs=[128],degrees=[3],ranks=[528],cases=['low_mach_lf'],
                partition='debug',walltime='00:15:00')
            with patch.object(w.subprocess,'run') as run,patch.object(w.subprocess,'check_output') as command:
                with contextlib.redirect_stdout(io.StringIO()):w.prepare(args)
                run.assert_not_called();command.assert_not_called()
            manifest=json.loads((args.output/'suite.json').read_text())
            self.assertEqual(manifest['cases'],['low_mach_lf'])
            self.assertEqual(len(manifest['jobs']),1)
            job=manifest['jobs'][0]
            spec=json.loads((Path(job['folder'])/'spec.json').read_text())
            self.assertEqual((spec['dofs'],spec['degrees'],spec['cases'],spec['partition']),
                             (128,[3],['low_mach_lf'],'debug'))

    def test_collect_selected_case_finishes_without_other_variants(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);job=root/'job';job.mkdir();result=root/'result';result.mkdir()
            w.save(job/'submission.json',dict(results=str(result)))
            record=dict(case_id='d128_p3_low_mach_lf',ranks=528,cycle_seconds=.5,
                        dt_star=.0006,final=dict(time=.0048,T_min=350.))
            w.save(result/'summary.json',dict(records=[record],errors=[],finished=True))
            w.save(root/'suite.json',dict(degrees=[3],cases=['low_mach_lf'],jobs=[dict(folder=str(job))]))
            with contextlib.redirect_stdout(io.StringIO()):w.collect(argparse.Namespace(folder=root))
            report=json.loads((root/'scaling_summary.json').read_text())
            self.assertEqual(report['pending'],[])
            self.assertEqual(report['lowest_measured'][0]['ranks'],528)

    def test_probe_uses_evaluated_bound_not_shortened_probe_dt(self):
        self.assertEqual(w.probe_limit(dict(dt_advection=2.,dt_diffusion=2.,dt_combined=1.),3.),1.)
        self.assertEqual(w.probe_limit(dict(dt_advection=2.,dt_diffusion=2.,dt_combined=1.),.5),.5)
        with self.assertRaises(ValueError):
            w.probe_limit(dict(dt_advection=float('inf'),dt_diffusion=2.,dt_combined=1.),3.)

    def test_layout_multiple_nodes_and_overlap(self):
        nodes=['a','b','c','d']
        log='\n'.join('[0] MPI startup(): {} {} {} {{{}}}'.format(rank,1000+rank,
                     nodes[rank//48],rank%48) for rank in range(192))
        self.assertTrue(w.placement(log,nodes,192)['verified'])
        with self.assertRaisesRegex(ValueError,'Overlapping'):
            w.placement(log.replace('1001 a {1}','1001 a {0}'),nodes,192)

    def test_launcher_255_rejected_after_normal_endpoint(self):
        case,plan=w.get_case(64,3,'low_mach_lf')
        case['Time']['final time']='1e-9'
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);binary=root/'binary';binary.write_text('fixture only')
            out=root/'run'
            def process(command,**kwargs):
                w.save(out/'status.json',dict(completed=True,error='',mpi_ranks=96,steps=1,
                    rejected_steps=0,time=1e-9,wall_seconds=1))
                return argparse.Namespace(returncode=255)
            with patch.object(w.subprocess,'run',side_effect=process):
                with self.assertRaisesRegex(ValueError,'MPI exit 255'):
                    w.launch(case,plan,out,96,['a','b'],binary,1)

    def test_normal_probe_launch_writes_plot_reference_metadata(self):
        case,plan=w.get_case(64,3,'reacting_ching')
        case['Time']['final time']='1e-9'
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);binary=root/'binary';binary.write_text('fixture only')
            out=root/'run'
            def process(command,**kwargs):
                w.save(out/'status.json',dict(completed=True,error='',mpi_ranks=96,steps=1,
                    rejected_steps=0,time=1e-9,wall_seconds=1))
                rows=fake_rows(1,1e-9)
                with (out/'history.csv').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                return argparse.Namespace(returncode=0)
            with patch.object(w.subprocess,'run',side_effect=process):
                status,hist=w.launch(case,plan,out,96,['a','b'],binary,1)
            self.assertTrue(status['completed'])
            setup=json.loads((out/'tgv_setup.json').read_text())
            self.assertEqual(setup['reference_mach'],.5)
            self.assertEqual(setup['reference_reynolds'],1600.)
            self.assertEqual(setup['correction'],'ching')
            self.assertEqual(setup['final_time_s'],1e-9)

    def test_collect_chooses_fastest_and_checks_numerical_agreement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);jobs=[]
            for ranks,cost in ((96,2.),(192,1.2)):
                directory=root/('job'+str(ranks));directory.mkdir()
                result=root/('result'+str(ranks));result.mkdir()
                w.save(directory/'submission.json',dict(results=str(result)))
                record=dict(case_id='d64_p3_low_mach_lf',dofs=64,actual_dofs=64,degree=3,
                    case='low_mach_lf',ranks=ranks,steps=8,cycle_seconds=cost,rk_seconds=cost*.8,
                    dt_star=.001,final=dict(T_min=350.,T_max=351.,integral_rho=1.,integral_rhoE=-1.,time=.008))
                w.save(result/'summary.json',dict(records=[record],errors=[],finished=True))
                jobs.append(dict(folder=str(directory),dofs=64,ranks=ranks))
            w.save(root/'suite.json',dict(jobs=jobs,degrees=[3]))
            with contextlib.redirect_stdout(io.StringIO()):w.collect(argparse.Namespace(folder=root))
            report=json.loads((root/'scaling_summary.json').read_text())
            self.assertEqual(report['lowest_measured'][0]['ranks'],192)
            self.assertEqual(report['errors'],[])
            path=root/'result192/summary.json';record=json.loads(path.read_text())
            record['records'][0]['final']['T_max']=352
            w.save(path,record)
            with contextlib.redirect_stdout(io.StringIO()):self.assertTrue(w.collect(argparse.Namespace(folder=root)))

    def test_execute_probe_plus_bounded_main(self):
        original_case,original_plan=w.get_case(64,3,'low_mach_lf')
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'build-pravega-mpi').mkdir()
            (root/'build-pravega-mpi/reactive_euler_3d').write_text('fixture only')
            path=root/'spec.json';w.save(path,dict(mode='scale',dofs=64,degrees=[3],cases=['low_mach_lf'],ranks=96))
            calls=[]
            dt=float(original_case['Time']['dt max'])/2
            def launch(case,plan,folder,ranks,nodes,binary,maximum):
                calls.append((maximum,int(case['Time']['max steps']),int(case['Time']['max retries']),float(case['Time']['final time'])))
                folder.mkdir(parents=True)
                log='\n'.join('[0] MPI startup(): {} {} {} {{{}}}'.format(rank,1000+rank,
                    nodes[rank//48],rank%48) for rank in range(96))
                (folder/'run.log').write_text(log)
                return dict(steps=1 if maximum==1 else 8),fake_rows(1 if maximum==1 else 8,dt)
            env=dict(SLURM_JOB_ID='fixture',SLURM_NTASKS='96',SLURM_JOB_NODELIST='a,b')
            with patch.object(w,'ROOT',root),patch.object(w,'get_case',return_value=(original_case,original_plan)), \
                 patch.object(w,'launch',side_effect=launch),patch.object(w.subprocess,'check_output',return_value='a\nb\n'), \
                 patch.dict(os.environ,env):
                with contextlib.redirect_stdout(io.StringIO()):result=w.execute(argparse.Namespace(spec=path))
            self.assertFalse(result)
            self.assertEqual([(a,b,c) for a,b,c,d in calls],[(1,1,0),(10,10,0)])
            self.assertAlmostEqual(calls[1][3],8*dt)
            summary=json.loads((root/'results/pravega_scale_fixture/summary.json').read_text())
            self.assertEqual(summary['records'][0]['cycle_seconds'],2.)
            self.assertEqual(summary['errors'],[])

    def test_no_production_without_measured_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'measurements.json';w.save(path,dict(records=[],errors=[]))
            args=argparse.Namespace(measurements=path,dofs=64,degree=3,case='low_mach_lf',ranks=96)
            with self.assertRaisesRegex(ValueError,'scaling results'):
                w.prepare_production(args)


if __name__=='__main__':unittest.main()
