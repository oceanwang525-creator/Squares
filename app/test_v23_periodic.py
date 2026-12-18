"""CPU-only checks for the v23 periodic candidate generator."""
import itertools
import math
import unittest

import numpy as np

from v23_periodic import (
    _center, _index, _independent, _radius, _same, _sat, _stitch,
    generate_periodic, periodic_donor_ids,
)


def grid(k):
    return np.array([(x + .5, y + .5, 0.) for x in range(k) for y in range(k)])


class PeriodicTests(unittest.TestCase):
    def test_smallest_compatible_tolerance_exhaustive(self):
        # Inputs are mutually separated within each parent. Enumerate *all*
        # subsets, checking both cardinality and the bottleneck tradeoff.
        rng = np.random.default_rng(78)
        for _ in range(25):
            a = np.array([[x, 0., 0.] for x in (0., 2., 4.)])
            b = np.array([[x, 0., 0.] for x in (1., 3., 5.)])
            b[:, 0] += rng.uniform(-.05, .05, len(b))
            all_rows = np.vstack([a, b])
            def peak(q):
                i, j = np.triu_indices(len(q), 1)
                return float(np.maximum(0, 1 - np.abs(q[i, 0] - q[j, 0])).max(initial=0))
            choices = [(size, peak(all_rows[list(z)]))
                       for size in range(7) for z in itertools.combinations(range(6), size)]
            cap = .032
            maximum = max(k for k, overlap in choices if overlap <= cap)
            self.assertEqual(len(_independent(a, b, cap)), maximum)
            for n in range(3, 7):
                q = _independent(a, b, cap, n)
                if n > maximum:
                    self.assertEqual(len(q), maximum)
                else:
                    self.assertGreaterEqual(len(q), n)
                    self.assertAlmostEqual(peak(q), min(ov for k, ov in choices if k >= n))

    def test_grow_and_shrink_grid(self):
        for d in (1, -1, 2, -2):
            q = _stitch(grid(5 - d), 5 - d, d, 25, .022, 0, np.random.default_rng(123))
            self.assertEqual(q.shape, (25, 3))
            self.assertEqual(_center(q)[1], 5.0)
            self.assertEqual(set(map(tuple, q)), set(map(tuple, grid(5))))

    def test_generation(self):
        inc = grid(5)[:-1]
        d1, d2 = grid(6), grid(4)
        d2[:, :2] -= [12., 7.]
        d2[:, 2] = math.pi / 2
        donors = [inc, d1, d2]
        orig = [q.copy() for q in donors]
        seeds = generate_periodic(24, 5., donors, seconds=4., max_seeds=3)
        self.assertTrue(0 < len(seeds) <= 3)
        np.testing.assert_allclose(seeds, generate_periodic(24, 5., donors, seconds=4., max_seeds=3))
        for q in seeds:
            self.assertEqual(q.shape, (24, 3))
            self.assertTrue(np.isfinite(q).all())
            self.assertFalse(_same(q, _index(_center(inc)[0])))
            self.assertLessEqual((np.abs(q[:, :2]) + _radius(q)[:, None]).max(), 2.5 + 1e-12)
            self.assertLessEqual(_sat(q, q, *np.triu_indices(len(q), 1)).max(), 1e-12)
        for q, old in zip(donors, orig):
            np.testing.assert_array_equal(q, old)

    def test_d4_angle_and_permutation(self):
        q = grid(4)[:-1]
        q[:, 2] = np.linspace(-.3, .3, len(q))
        q, _ = _center(q)
        refl = q[::-1, [1, 0, 2]].copy()
        refl[:, 2] = -refl[:, 2] + math.pi / 2
        self.assertTrue(_same(refl, _index(q)))
        refl[0, 2] += .25
        self.assertFalse(_same(refl, _index(q)))

    def test_no_incumbent_and_limits(self):
        grid5 = grid(5)
        self.assertEqual(generate_periodic(25, 5., [grid5, grid(4)], seconds=3), [])
        self.assertEqual(generate_periodic(25, 5., [grid5], seconds=3), [])
        self.assertEqual(generate_periodic(24, 5., [grid5[:-1], grid(4)], seconds=0), [])
        self.assertEqual(generate_periodic(24, 5., [grid5[:-1], grid(4)], max_seeds=0), [])
        self.assertEqual(periodic_donor_ids(24, {24: 5., 16: 4., 36: 6., 400: 20.}), [16, 36])


if __name__ == '__main__':
    unittest.main()
