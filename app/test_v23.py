"""Run from the isolated runtime via run.py test [--cpu-only]."""
import unittest
import numpy as np
import test_v23_cut
import test_v23_periodic
from v23_search import SearchPlan, shortlist, parents_for, build_seeds


class SearchTest(unittest.TestCase):
    def test_coverage_and_replay(self):
        plan = SearchPlan()
        L = {602:25., 381:20.}
        ref = {602:24.994, 381:19.999}
        picks = [plan.pick(L,L,ref)[:2] for i in range(4)]
        self.assertEqual(picks, [(r,n) for n in (602,381) for r in ('periodic','cut')])
        q = np.zeros((602,3))
        plan.offer(602,25.001,q,25.,.16)
        plan.offer(602,25.0001,q,25.,.02)
        self.assertEqual(plan.parents[602][0],25.001)
        self.assertEqual(plan.pick(L,L,ref)[:2], ('replay',602))
        self.assertFalse(plan.parents)

    def test_gate(self):
        candidates = [(0,None,25.0001,.01,0),(0,None,25.003,.2,0),
                      (0,None,25.004,.4,0),(0,None,24.999,.01,0)]
        self.assertEqual(shortlist(candidates,25.),[candidates[3],candidates[1]])

    def test_real_shapes(self):
        from cert_publish import CertifiedBookManager
        bm = CertifiedBookManager()
        for route in ('periodic','cut'):
            count = 0
            for n in (602,989,381):
                parents = parents_for(route,n,bm,{},None)
                qs = build_seeds(route,n,bm.Ls[n],parents,2026)
                count += len(qs)
                self.assertTrue(all(q.shape == (n,3) and np.isfinite(q).all() for q in qs))
            self.assertGreater(count,0)
            print(f'[PASS] {route}: {count} finite seeds on real layouts',flush=True)


def run_all():
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite([loader.loadTestsFromModule(test_v23_cut),
                                loader.loadTestsFromModule(test_v23_periodic),
                                loader.loadTestsFromTestCase(SearchTest)])
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError('v23 search tests failed')
