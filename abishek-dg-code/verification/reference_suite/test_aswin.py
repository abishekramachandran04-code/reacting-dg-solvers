"""Checks for the Aswin case adapter; no time integration or MPI launch."""
import tempfile
import unittest
from pathlib import Path
import cantera as ct
import numpy as np
import aswin
from common import HERE, SPECIES, table, csv, save


class AdapterChecks(unittest.TestCase):
    def test_only_problem_input_output_and_print_precision_change(self):
        original=aswin.SOURCE.read_text()
        changed,kernels=aswin.adapt_source(original)
        for name in ['LFflux','aux_calc','assemble_rhs','rk_update','rk_coeffs',
                     'bcs','setmassfraczeros','setmassfracsumunity','set_state']:
            self.assertIn(name,kernels)
        # Check all unchanged text, including constructor and non-void methods.
        def strip_adapted_functions(text):
            for name in ['initialize','output_results']:
                a,b=aswin.function_span(text,name)
                text=text[:a]+text[b:]
            return text.replace('std::cout<<std::setprecision(17);\n','')
        self.assertEqual(strip_adapted_functions(original),strip_adapted_functions(changed))

    def test_shared_profile_and_rank_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders=[Path(tmp)/'two',Path(tmp)/'four']
            for folder,ranks in zip(folders,[2,4]):
                folder.mkdir()
                aswin.write_input(HERE/'data',folder,32,1,ranks,1e-9,5e-9)
                self.assertEqual((folder/'input.in').read_text().splitlines()[0],str(32//ranks))
                prescribed=table(folder/'prescribed_nodes.csv')
                np.testing.assert_allclose(prescribed['p'],101325,rtol=0,atol=1e-10)
            self.assertEqual((folders[0]/'initial_nodes.dat').read_bytes(),
                             (folders[1]/'initial_nodes.dat').read_bytes())
            # Recover the actual prescribed conservative states using Cantera.
            values=np.loadtxt(folders[0]/'initial_nodes.dat',skiprows=3)[:,2:]
            gas=ct.Solution(str(HERE/'data/LiDryer.yaml'))
            for U,expected in zip(values,prescribed):
                rho=U[0]; u=U[1]/rho
                gas.Y=U[3:]/rho; gas.UV=U[2]/rho-.5*u*u,1/rho
                self.assertAlmostEqual(gas.P,expected['p'],delta=1e-3)
                self.assertAlmostEqual(gas.T,expected['T'],delta=1e-5)
                self.assertAlmostEqual(u,expected['u'],delta=1e-13)

    def test_centers_recover_from_conservative_polynomial(self):
        gas=ct.Solution(str(HERE/'data/LiDryer.yaml'))
        U,_=aswin.sample_input(HERE/'data',gas,[.0149,.0151])
        names=['rho','rhou','rhoE',*('rhoY_'+s for s in SPECIES)]
        raw=np.zeros(2,dtype=[(name,float) for name in names])
        for k,name in enumerate(names): raw[name]=U[:,k]
        actual=aswin.centers(raw,gas,1,1,.03)[0]
        mean=U.mean(axis=0); rho=mean[0]; u=mean[1]/rho
        gas.Y=mean[3:]/rho; gas.UV=mean[2]/rho-.5*u*u,1/rho
        np.testing.assert_allclose(actual,[.015,rho,u,gas.T,gas.P,mean[2],*(mean[3:]/rho)],rtol=1e-10)
        np.testing.assert_allclose(actual[1:3],[rho,u],rtol=0,atol=1e-15)

    def test_zero_degree_extends_only_basis_rules_and_spacing(self):
        np.testing.assert_array_equal(aswin.nodes(0),[.5])
        base,_=aswin.adapt_source(aswin.SOURCE.read_text())
        changed,extended=aswin.extend_p0(base)
        self.assertIn('make_grid_and_dofs',extended)
        self.assertIn('assemble_mass_matrix',extended)
        for name in ['LFflux','dif_flux_function_local','adv_flux_function_local','bcs',
                     'set_state','setmassfraczeros','setmassfracsumunity','rk_coeffs','rk_update','run']:
            self.assertNotIn(name,extended)
        # Higher-degree manual matrices must be exactly the supplied ones.
        a,b=aswin.function_span(base,'assemble_mass_matrix')
        c,d=aswin.function_span(changed,'assemble_mass_matrix')
        self.assertEqual(base[a:b].split('case 1:',1)[1],changed[c:d].split('case 1:',1)[1])
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            aswin.write_input(HERE/'data',folder,32,0,4,1e-10,5e-10)
            prescribed=table(folder/'prescribed_nodes.csv')
            np.testing.assert_allclose(prescribed['x'],(np.arange(32)+.5)*.03/32,rtol=0,atol=1e-17)
            self.assertEqual(len(np.loadtxt(folder/'initial_nodes.dat',skiprows=3)),32)

    def test_saved_reference_provenance_and_time(self):
        previous=aswin.check_saved_references(HERE/'data',aswin.DEFAULT_OURS,aswin.DEFAULT_PELEC,1e-5)
        self.assertTrue(previous['completed'])
        with self.assertRaises(ValueError):
            aswin.check_saved_references(HERE/'data',aswin.DEFAULT_OURS,aswin.DEFAULT_PELEC,5e-9)

    def test_baseline_report_with_synthetic_equal_states(self):
        # Synthetic files exercise final-time comparison/reporting without a simulation.
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); refs=root/'references'; refs.mkdir()
            case=root/'aswin'; (case/'soln').mkdir(parents=True)
            shutil.copyfile(HERE/'data/LiDryer.yaml',refs/'LiDryer.yaml')
            n=1024; length=.03
            gas=ct.Solution(str(refs/'LiDryer.yaml')); gas.TPX=700,101325,'H2:1,O2:1,N2:3.76'
            rho=gas.density; u=.3; U=[rho,rho*u,rho*(gas.int_energy_mass+.5*u*u),*(rho*gas.Y)]
            x=((np.arange(n)[:,None]+np.array([0,1])[None,:])*length/n).ravel()
            raw=np.column_stack([np.repeat(np.arange(n),2),np.tile([0,1],n),x,
                np.tile([*U[:3],gas.T,gas.P,*U[3:]],(2*n,1))])
            names=['cell','node','x','rho','rhou','rhoE','T','p',*('rhoY_'+s for s in SPECIES)]
            for iteration in [0,2]:
                for rank in [0,1]: csv(case/'soln'/f'nodes_{iteration}_{rank}.csv',names,raw[rank*n:(rank+1)*n])
            csv(case/'prescribed_nodes.csv',['cell','node','x','T','p','u'],
                np.column_stack([raw[:,:3],np.tile([gas.T,gas.P,u],(2*n,1))]))
            np.savetxt(case/'wtimes.out',[1.,.8,.2])
            fields=['x','rho','u','T','p','rhoE',*('Y_'+s for s in SPECIES)]
            state=np.column_stack([(np.arange(n)+.5)*length/n,np.tile([rho,u,gas.T,gas.P,U[2],*gas.Y],(n,1))])
            for name in ['our_initial.csv','our_final.csv']:
                csv(refs/name,['xi',*fields],np.column_stack([np.full(n,.5),state]))
            np.savez(refs/'pelec_profiles.npz',**{label+'_'+k:state[:,i]
                for label in ['initial','final'] for i,k in enumerate(fields)})
            save(root/'manifest.json',dict(cells=n,degree=1,ranks=2,steps=2,length_m=length,
                actual_time_s=1e-5,wall_s=1.,mode='baseline'))
            report=aswin.analyze(root)
            self.assertLess(report['errors_vs_pelec']['p']['max_abs'],1e-3)
            self.assertEqual(report['our_errors_vs_pelec']['p']['max_abs'],0)
            self.assertTrue((root/'comparison.png').is_file())
            self.assertTrue((root/'pressure_projection.png').is_file())


if __name__=='__main__': unittest.main()
