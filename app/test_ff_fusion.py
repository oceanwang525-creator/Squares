"""Regression tests for the optional offline candidate source and cost policy."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ff_fusion import fuse, native
from ff_policy import ClosedLayouts, YieldPolicy
from ff_py_bridge import PyBridge
from v231_search import AdaptivePlan, forge_source, timed_generate


class TestFusion(unittest.TestCase):
    def test_closed_is_symmetry_and_angle_aware(self):
        q = np.array([[0.,0.,.2],[1.5,0.,.3],[-.1,2.1,.4]])
        closed = ClosedLayouts()
        closed.add(3, 4., 4.0002, q)
        z = q[::-1].copy()
        z[:, 0] = 14. - z[:, 0]
        z[:, 2] = np.pi/2 - z[:, 2]
        self.assertTrue(closed.duplicate(3, 4., 4.0003, z))
        self.assertFalse(closed.duplicate(3, 4., 4.0001, z))
        self.assertFalse(closed.duplicate(3, 4., 3.9999, z))
        self.assertFalse(closed.duplicate(3, 3.99, 4.0003, z))
        z[1, 2] += .003
        self.assertFalse(closed.duplicate(3, 4., 4.0003, z))
        closed.clear()
        self.assertFalse(closed.duplicate(3, 4., 4.0003, q))

    def test_dual_direct_only(self):
        policy = YieldPolicy(forge=True)
        report = dict(wins=[459], sha256='ours')
        meta = dict(valid=[1000,1000], sha256='ours',
                    improvements={'459':'v232_hyper:v23_forge'},
                    gains={'459':['0.0000012','0.0000011']})
        for bad in (dict(valid=[999,1000]),dict(sha256='other'),
                    dict(gains={'459':['0.1']}),dict(gains={'459':['0.1','-0.1']}),
                    dict(improvements={'459':'v232_hyper:cascade'})):
            policy.credit(dict(meta, **bad), report, 459)
        self.assertFalse(policy.gain)
        policy.credit(meta, report, 459)
        self.assertAlmostEqual(policy.gain['forge'],1.1e-6)

    def test_cost_and_expiry(self):
        p = YieldPolicy(forge=True)
        with patch('ff_policy.time.monotonic', side_effect=[1.,2.,3602.]):
            p.record('seam',seconds=100.,gain=1e-6,pull=True)
            p.record('forge',seconds=1.,gain=1e-6,pull=True)
            p.choose(False)
            self.assertEqual(p.choose(False),'forge')
            p.record('cut',pull=True)
        self.assertEqual(p.pulls['seam'],0)
        self.assertEqual(p.gain['seam'],0.)
        self.assertEqual(p.cost['seam'],0.)
        self.assertEqual(p.pulls['forge'],1)

    def test_limited_exploration(self):
        L = {459:21.89,602:24.97}
        weight = {459:.001,602:.005}
        plan = AdaptivePlan(source='pinned')
        plan.failed[459] = 2
        plan.seam_visits[459] = 2
        seen = []
        for turn in range(1,101):
            arm,n,_ = plan.pick(weight,L,L)
            plan.policy.record(arm,pull=True)
            if arm == 'forge':
                seen.append((turn,n))
            self.assertNotEqual(arm,'replay')
        self.assertEqual(seen[0], (10,459))
        self.assertTrue(all(turn%10==0 for turn,n in seen))
        plan.policy.forge = False
        self.assertTrue(all(plan.pick(weight,L,L)[0] != 'forge' for _ in range(40)))

    def test_reject_modified_source_and_invalid_packs(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'python'/'familyforge'
            path.mkdir(parents=True)
            (path/'konig_splice.py').write_text('raise RuntimeError()')
            with self.assertRaisesRegex(ValueError, 'Unexpected FamilyForge source'):
                PyBridge(d, {}, {})
        with patch.dict(os.environ, SQUARES_FAMILYFORGE=''):
            self.assertIsNone(forge_source())
        with self.assertRaises(ValueError):
            native('dummy', 36, 'cross_elite_graft', 1, 1, [np.zeros((35,3))])
        q = np.array([[x,y,0.] for x in range(6) for y in range(6)])
        self.assertEqual(fuse(q,6.,[q,q[1:],q*np.nan],42),[])

    @unittest.skipUnless(forge_source(), 'Optional FamilyForge source missing')
    def test_pinned_source_real_group(self):
        from cert_publish import CertifiedBookManager
        bm = CertifiedBookManager()
        plan = AdaptivePlan(source=forge_source())
        n = 602
        args = plan.prepare('forge',n,bm,{},None)
        self.assertLess(len(args[0][1]),20)
        qs,elapsed = timed_generate('forge',n,bm.Ls[n],*args,2**60 + 7)
        self.assertGreater(elapsed,0.)
        self.assertTrue(0 < len(qs) <= 8)
        self.assertTrue(all(q.shape==(n,3) and np.isfinite(q).all() for q in qs))
