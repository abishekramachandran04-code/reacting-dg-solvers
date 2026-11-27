"""Reference selection, provenance, normalization and non-extrapolation checks; no solver."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from verification.tgv import reference_plots as refs


class ReferenceTests(unittest.TestCase):
    def plan(self,family):
        return dict(family=family,reference_reynolds=1600.,reference_mach=.1 if family=='low_mach' else .5)

    def test_all_bundled_sources(self):
        for family,expected in [('low_mach',3),('compressible',3),('reacting',2)]:
            reference=refs.load_reference(self.plan(family))
            self.assertTrue(reference['available'])
            self.assertEqual(reference['dataset']['family'],family)
            self.assertEqual(len(reference['curves']),expected)
            for curve in reference['curves']:
                self.assertTrue(np.isfinite(curve['y']).all())
                self.assertTrue((np.diff(curve['x'])>0).all())

    def test_mach_reynolds_selection(self):
        plan=self.plan('compressible'); plan['reference_mach']=1.25
        self.assertFalse(refs.load_reference(plan)['available'])
        plan=self.plan('reacting'); plan['reference_reynolds']=800.
        self.assertFalse(refs.load_reference(plan)['available'])

    def test_no_extrapolation(self):
        x=np.array([1.,2.,3.]); y=x*x
        t,v=refs.clipped(x,y,-20.,20.)
        np.testing.assert_array_equal(t,x)
        np.testing.assert_array_equal(v,y)
        t,v=refs.clipped(x,y,1.5,2.5)
        np.testing.assert_allclose(t,[1.5,2.,2.5])
        np.testing.assert_allclose(v,[2.5,4.,6.5])
        self.assertEqual(len(refs.clipped(x,y,0.,.1)[0]),0)

    def test_chemistry_time_conversion_and_peak_avoidance(self):
        reference=refs.load_reference(self.plan('reacting'))
        growth,temperature=reference['curves']
        self.assertAlmostEqual(growth['y'][0],1.)
        peak=growth['x'][np.argmax(growth['y'])]
        self.assertLess(abs(peak-6.4),.08)
        self.assertGreater(temperature['x'][-1],10.)
        data=dict(enstrophy_star=np.array([2.,3.,4.]),enstrophy_lifted_star=np.array([3.,4.,6.]))
        series=refs.our_series(dict(data=data),'enstrophy_growth')
        np.testing.assert_allclose(series[0][1],[1,1.5,2])
        np.testing.assert_allclose(series[1][1],[1,4/3,2])

    def test_hash_tampering_rejected(self):
        reference=refs.load_reference(self.plan('compressible'))
        spec=reference['dataset']['curves'][0]
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/spec['file']; path.write_text('time_star,value\n0,1\n1,2\n')
            with self.assertRaisesRegex(ValueError,'checksum'):
                refs.read_curve(spec,Path(temporary))

    def test_distinct_observables_and_legacy_gradients(self):
        reference=refs.load_reference(self.plan('compressible'))
        self.assertEqual({curve['quantity'] for curve in reference['curves']},
            {'kinetic_energy_star','solenoidal_dissipation_star','dilatational_dissipation_star'})
        record=dict(data=dict(solenoidal_dissipation=np.array([4.,8.])),dissipation_scale=2.)
        np.testing.assert_array_equal(refs.our_series(record,'solenoidal_dissipation_star')[0][1],[2,4])
        record['data']['solenoidal_dissipation_lifted_star']=np.array([3.,5.])
        self.assertEqual(len(refs.our_series(record,'solenoidal_dissipation_star')),2)


if __name__=='__main__': unittest.main()
