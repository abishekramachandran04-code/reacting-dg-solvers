"""Offline launch checks; never executes MPI, solver, SSH or sbatch."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from hpc.pravega.tgv128 import campaign as c


class CampaignTests(unittest.TestCase):
    def test_pinned_cases(self):
        for name in c.assets()['cases']:
            case,plan=c.load_case(128,3,name)
            self.assertEqual(case['Mesh']['cells'],'32,32,32')
            self.assertEqual(case['Numerics']['fluid gauss points'],'6')
            self.assertEqual(case['Numerics']['chemistry gauss points'],'4')
            self.assertEqual(case['Time']['integrator'],'ssprk3')
            self.assertEqual(plan['reference_reynolds'],1600.)
        case,plan=c.load_case(128,3,'compressible_hllc_200k_ching')
        self.assertEqual(case['Numerics']['correction'],'ching')
        self.assertEqual(plan['thermo_temperature_range_K'],[200.,6000.])
        self.assertEqual(plan['reference_mach'],.5)

    def test_reject_wrong_mesh_or_endpoint(self):
        for values in [(64,3,'low_mach_lf',20.),(128,2,'low_mach_lf',20.),(128,3,'low_mach_lf',10.)]:
            with self.assertRaises(ValueError):c.load_case(*values)

    def test_prepare_two_independent_production_jobs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);template=root/'template'
            template.write_text('\n'.join(['#!/bin/sh','#SBATCH --job-name=original',
                '#SBATCH --nodes=2','#SBATCH --ntasks-per-node=48','#SBATCH --partition=debug',
                '#SBATCH --time=00:20:00','#SBATCH -o console-%j.out',
                '# Prepend the same working two-node debug dependency prefix'])+'\n')
            args=argparse.Namespace(output=root/'prepared',ranks=1536,partition='medium',walltime='08:00:00',template=template)
            with patch.object(c.w.subprocess,'run') as run,patch.object(c.w.subprocess,'check_output') as command:
                with contextlib.redirect_stdout(io.StringIO()):c.prepare(args)
                run.assert_not_called();command.assert_not_called()
            suite=json.loads((args.output/'suite.json').read_text())
            self.assertEqual(len(suite['jobs']),2)
            for job in suite['jobs']:
                path=Path(job['folder'])
                spec=json.loads((path/'spec.json').read_text())
                self.assertEqual(spec['cases'],[job['case']])
                self.assertTrue(spec['bounded_preflight'])
                text=(path/'jobscript').read_text()
                self.assertIn('--nodes=32',text)
                self.assertIn('--partition=medium',text)
                self.assertIn('campaign.py',text)
                self.assertNotIn('scaling_suite/workflow.py execute',text)

    def test_failed_preflight_does_not_start_production(self):
        case,plan=c.load_case(128,3,'low_mach_lf');plan['allocation_seconds']=28800
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(c.w,'launch',side_effect=ValueError('preflight failed')),patch.object(c.w,'production') as production:
                with self.assertRaisesRegex(ValueError,'preflight failed'):
                    c.checked_production(case,plan,Path(temporary)/'run',96,['a','b'],Path('binary'))
                production.assert_not_called()

    def test_preflight_resets_original_initial_condition_before_production(self):
        self.check_preflight(28800,False)

    def test_insufficient_walltime_blocks_full_trajectory(self):
        self.check_preflight(1,True)

    def check_preflight(self,allocation,blocked):
        case,plan=c.load_case(128,3,'low_mach_lf');plan['allocation_seconds']=allocation
        original_final=case['Time']['final time'];original_output=case['Output']['directory']
        calls=[]
        def launch(selected,metadata,folder,ranks,nodes,binary,maximum):
            calls.append((maximum,selected['Time']['final time'],selected['Time']['max retries']))
            selected['Output']['directory']=str(folder)
            folder.mkdir(parents=True);(folder/'run.log').write_text('mock placement')
            rows=[dict(dt_combined=1e-8,dt_advection=2e-8,dt_diffusion=2e-8,
                       dt_star=.001,wall_seconds=float(i)) for i in range(9)]
            return dict(steps=1 if maximum==1 else 8),rows
        def production(selected,metadata,folder,ranks,nodes,binary):
            self.assertEqual(selected['Time']['final time'],original_final)
            self.assertEqual(selected['Output']['directory'],original_output)
            folder.mkdir();(folder/'plot_status.json').write_text('{"completed":true}')
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(c.w,'launch',side_effect=launch),patch.object(c.w,'placement',return_value={'verified':True}), \
                 patch.object(c.w,'production',side_effect=production) as full:
                with contextlib.redirect_stdout(io.StringIO()):
                    if blocked:
                        with self.assertRaisesRegex(ValueError,'70%'):
                            c.checked_production(case,plan,Path(temporary)/'run',96,['a','b'],Path('binary'))
                    else:c.checked_production(case,plan,Path(temporary)/'run',96,['a','b'],Path('binary'))
                self.assertEqual(full.call_count,0 if blocked else 1)
                self.assertEqual([item[0] for item in calls],[1,10])
                self.assertTrue(all(item[2]=='0' for item in calls))


if __name__=='__main__':unittest.main()
