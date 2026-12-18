"""Unit tests for the standalone v23 weighted contact-cut feeder."""
import itertools
import math
import unittest

import numpy as np

from v23_cut import _cut, _fit, _penetration, _radius, generate_cut_seeds


class ContactCutTests(unittest.TestCase):
    def test_objective_matches_exhaustive_search(self):
        rng = np.random.default_rng(318)
        for _ in range(32):
            na, nb = rng.integers(1, 5, size=2)
            pa = rng.integers(-32, 33, size=na)
            pb = rng.integers(-32, 33, size=nb)
            i, j = np.indices((na, nb)).reshape(2, -1)
            ov = rng.choice([-.02, 0, .003, .014, .015, .016, .98], len(i))
            tol = .015

            def objective(x, y):
                selected = x[i] & y[j]
                if np.any(ov[selected] > tol):
                    return (-1, -1)
                penalty = np.rint(24*(np.maximum(ov[selected], 0)/tol)**2).sum()
                return (x.sum() + y.sum(), pa @ x + pb @ y - penalty)

            best = max(objective(z[:na], z[na:]) for z in
                       map(np.array, itertools.product((False, True), repeat=na+nb)))
            self.assertEqual(objective(*_cut(pa, pb, i, j, ov, tol)), best)

    def test_reflections_preserve_signed_contacts(self):
        q = np.array([[2., 2., .22], [2.94, 2.5, -.5], [1.1, 1.2, -1.1]])
        i, j = np.triu_indices(3, k=1)
        before = _penetration(q, q, i, j)
        for sym in range(8):
            r = _fit(q, 4., sym, 0.5)
            np.testing.assert_allclose(_penetration(r, r, i, j), before, atol=1e-13)

    def test_exact_n_and_safety(self):
        # Two packings with independently offset strips. Splicing whole strips
        # yields a nontrivial crossover without overlapping any of the tiles.
        a = np.array([[x+.5, y+.5+(.12 if x%2 else .01), 0.]
                      for x in range(5) for y in range(5)])
        b = a.copy()
        b[:, 1] = 6 - b[:, 1]
        b[:, 2] += math.pi / 2
        old_a, old_b = a.copy(), b.copy()
        seeds = generate_cut_seeds(25, 5.14, [a, b], seconds=5)
        again = generate_cut_seeds(25, 5.14, [a, b], seconds=5)
        self.assertGreater(len(seeds), 0)
        self.assertLessEqual(len(seeds), 4)
        np.testing.assert_array_equal(seeds, again)
        np.testing.assert_array_equal(old_a, a)
        np.testing.assert_array_equal(old_b, b)
        i, j = np.triu_indices(len(a), k=1)
        for q in seeds:
            self.assertEqual(q.shape, (25, 3))
            self.assertTrue(np.isfinite(q).all())
            self.assertLessEqual(_penetration(q, q, i, j).max(), .027)
            r = _radius(q)[:, None]
            self.assertGreaterEqual((q[:, :2] - r).min(), -1e-10)
            self.assertLess((q[:, :2] + r).max(), 5.14)

    def test_trivial_and_invalid_requests(self):
        grid = np.array([[x+.5, y+.5, 0.] for x in range(4) for y in range(4)])
        self.assertEqual(generate_cut_seeds(16, 4., [grid]), [])
        self.assertEqual(generate_cut_seeds(16, 4.2, [grid], seconds=0), [])
        self.assertEqual(generate_cut_seeds(16, 4.2, [grid], max_seeds=0), [])
        self.assertEqual(generate_cut_seeds(16, 4.2, []), [])
        with self.assertRaises(ValueError):
            generate_cut_seeds(16, 4.2, [grid[1:]])
        with self.assertRaises(ValueError):
            generate_cut_seeds(16, 4.2, [grid, np.array([[1., 1., np.nan]])])


if __name__ == "__main__":
    unittest.main()
