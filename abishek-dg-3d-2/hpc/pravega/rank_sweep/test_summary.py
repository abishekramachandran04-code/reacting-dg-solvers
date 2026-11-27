"""Local fixture tests of timing analysis and failure checks; never runs MPI or DG."""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('rank_summary',Path(__file__).with_name('summarize.py'))
summary=importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def fixture(root, ranks, case, cycle):
    folder=root/('r'+str(ranks))/case
    folder.mkdir(parents=True)
    status=dict(completed=False,steps=10,rejected_steps=0,mpi_ranks=ranks,
                error=summary.CAP_ERROR,wall_seconds=100+10*cycle)
    (folder/'status.json').write_text(json.dumps(status))
    (folder/'exit_code.txt').write_text('1\n')
    rows=[]
    for step in range(11):
        rows.append(dict(step=step,time_star=step*.001,dt_star=.001 if step else 0,
            step_seconds=.8*cycle if step else 0,wall_seconds=100+step*cycle if step else 0,
            dt_advection=1.,dt_diffusion=2.,dt_combined=2/3.,rejected=0,newton_iterations=0,
            gmres_iterations=0,jacobian_products=0,preconditioner_builds=0,chemistry_linear_solves=0,
            T_min=350.,T_max=351.,integral_rho=1.,integral_rhoE=-100.,integral_rhoY_O2=.2))
    with (folder/'history.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    log=['[0] MPI startup(): Rank Pid Node name Pin cpu']
    for rank in range(ranks):
        log.append('[0] MPI startup(): {} {} {} {{{}}}'.format(rank,1000+rank,
            'nodeA' if rank<48 else 'nodeB',rank%48))
    (folder/'run.log').write_text('\n'.join(log)+'\n')
    return folder


class SummaryTests(unittest.TestCase):
    def test_warm_timing_and_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=fixture(Path(temporary),24,'case',2.)
            result=summary.measure(folder,24,['nodeA','nodeB'])
            self.assertEqual(result['median_step_cycle_seconds'],2.)
            self.assertEqual(result['median_rk_seconds'],1.6)
            self.assertTrue(result['placement']['verified'])
            self.assertEqual(result['placement']['ranks_per_host'],{'nodeA':24})

    def test_reject_failed_stage_even_with_ten_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=fixture(Path(temporary),12,'case',2.)
            status=json.loads((folder/'status.json').read_text());status['error']='Step rejected: EOS'
            (folder/'status.json').write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError,'intentional cap'):
                summary.measure(folder,12,['nodeA','nodeB'])

    def test_wrong_active_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=fixture(Path(temporary),12,'case',2.)
            with self.assertRaises(ValueError): summary.measure(folder,96,['nodeA','nodeB'])

    def test_overlap_rejected(self):
        log='[0] MPI startup(): 0 100 nodeA {0}\n[0] MPI startup(): 1 101 nodeA {0}\n'
        with self.assertRaisesRegex(ValueError,'Overlapping'):
            summary.placement(log,2,['nodeA','nodeB'])

    def test_unknown_mapping_is_explicitly_unverified(self):
        self.assertFalse(summary.placement('Unexpected format',12,['nodeA','nodeB'])['verified'])

    def test_two_node_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=fixture(Path(temporary),96,'case',1.)
            result=summary.measure(folder,96,['nodeA','nodeB'])
            self.assertEqual(result['placement']['ranks_per_host'],{'nodeA':48,'nodeB':48})

    def test_speedup_consistency_and_failure_reporting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'allocated_hosts.txt').write_text('nodeA\nnodeB\n')
            for case in summary.CASES:
                for ranks in summary.RANKS: fixture(root,ranks,case,24./ranks)
            with contextlib.redirect_stdout(io.StringIO()): result=summary.summarize(root)
            self.assertEqual(result['errors'],[])
            for case in summary.CASES:
                data=result['runs'][case]
                self.assertEqual(data['lowest_measured_seconds_per_step_ranks'],96)
                self.assertAlmostEqual(data['measurements']['96']['speedup_vs_12'],8.)
            folder=root/'r24'/summary.CASES[0]
            path=folder/'history.csv'
            with path.open(newline='') as stream:
                data=list(csv.DictReader(stream))
            data[-1]['T_max']='355'
            with path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
            with contextlib.redirect_stdout(io.StringIO()): result=summary.summarize(root)
            self.assertTrue(any('physical observables differ' in error for error in result['errors']))


if __name__=='__main__': unittest.main()
