"""CPU-only tests for partial-periodic seam repair."""
import math
import unittest

import numpy as np
from v23_periodic import _center, _index, _radius, _same, _sat
from v231_seam import _fit, _relax, generate_seam


def grid():
    return np.array([[x+.5, y+.5, 0.] for x in range(5) for y in range(5)])


class SeamTests(unittest.TestCase):
    def test_underfilled_donor(self):
        # The donor is missing two tiles. Its three staggered columns can
        # replace a proper subregion while the incumbent covers the holes.
        a = grid()
        b = a[:-2].copy()
        b[b[:,0] < 3, 1] += .22
        b[:, :2] += [200., -20.]
        b[:, 2] += math.pi/2
        donors = [a,b]
        original = [z.copy() for z in donors]
        seeds = generate_seam(25, 5.25, donors, seconds=3, max_seeds=4)
        self.assertGreater(len(seeds), 0)
        self.assertLessEqual(len(seeds), 4)
        index = [_index(_center(a)[0])]
        for z in seeds:
            self.assertEqual(z.shape, (25,3))
            self.assertTrue(np.isfinite(z).all())
            self.assertLessEqual((np.abs(z[:,:2]) + _radius(z)[:,None]).max(), 5.25/2)
            self.assertLessEqual(_sat(z,z,*np.triu_indices(25,1)).max(), .024)
            self.assertFalse(any(_same(z,other,.075) for other in index))
            index.append(_index(z))
        repeated = generate_seam(25,5.25,donors,seconds=3,max_seeds=4)
        np.testing.assert_allclose(seeds,repeated)
        for z,ref in zip(donors,original):
            np.testing.assert_array_equal(z,ref)

    def test_contact_projection(self):
        q = np.array([[-.45, .1, .21], [.45, .1, -.14]])
        before = _sat(q,q,np.array([0]),np.array([1]))[0]
        out = _relax(q,3.)
        after = _sat(out,out,np.array([0]),np.array([1]))[0]
        self.assertGreater(before,.1)
        self.assertLess(after,1e-6)
        np.testing.assert_array_equal(out[:,2],q[:,2])

    def test_wall_fit(self):
        q = grid()
        q[:,2] = np.linspace(-.5,.7,len(q))
        z = _fit(q,5.12)
        self.assertLessEqual((np.abs(z[:,:2]) + _radius(z)[:,None]).max(), 2.56 + 1e-12)
        np.testing.assert_array_equal(z[:,2],q[:,2])

    def test_limits(self):
        a = grid()
        self.assertEqual(generate_seam(25,5.25,[a]),[])
        self.assertEqual(generate_seam(25,5.25,[a,a],seconds=0),[])
        self.assertEqual(generate_seam(25,5.25,[a,a],max_seeds=0),[])
        self.assertEqual(generate_seam(25,5.25,[a[:-1],a]),[])
        self.assertEqual(generate_seam(25,5.25,[a,a*np.nan]),[])
        self.assertEqual(generate_seam(25,5.,[a,a]),[])


if __name__ == '__main__':
    unittest.main()
