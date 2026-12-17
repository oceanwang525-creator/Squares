import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=r'd:\Square\Squares'
sys.path[:0]=[rf'{ROOT}\.public-merge-inputs',ROOT,rf'{ROOT}\.cert-runtime',rf'{ROOT}\.optimization-deps']
from pathlib import Path
import difflib,hashlib
H=Path(__file__).resolve().parent
src=Path(ROOT)/'.public-merge-inputs/self_learner.py'
old=src.read_text(encoding='utf8')
q=old
def insert(anchor,new):
    global q
    if q.count(anchor)!=1:raise ValueError(anchor)
    q=q.replace(anchor,new)
insert('SCHEMA_VERSION = 5',"""from topo_niche import TopoNiche
from d4_cooldown import D4Cooldown

# Keep schema 5: _load_state appends missing operator records without
# resetting learned priors or touching any v16 D4-certified elites.
SCHEMA_VERSION = 5
BRIDGE_OP = 'backbone_bridge_crush'""")
insert("    'insert1_niche',\n]","    'insert1_niche',\n    BRIDGE_OP,\n]")
insert("DEFAULT_PARAMS = {","DEFAULT_PARAMS = {\n    BRIDGE_OP:             {},  # fixed, validated trust schedule; no online tuning")
insert("        self.state = self._load_state()",'''        self.state = self._load_state()
        # Immutable, transport-verified topology parents are never written
        # into slot-0, aged out by fine polishing or serialized as learner state.
        self.topo_niche = TopoNiche(data_dir)
        self.topology_gate = D4Cooldown()
        self.bridge_groups = ()
        self._bridge_dispatch = 0
        self._bridge_position = 0''')
insert('    def select_episode(self, Ls, tilts, exclude_n=None):', '''    def configure_bridge(self, groups):
        """Opt in only A/B-qualified groups backed by the verified pool."""
        pool = set(self.topo_niche.groups)
        self.bridge_groups = tuple(dict.fromkeys(
            int(n) for n in groups if 105 <= int(n) <= 1000 and int(n) in pool))
        self._bridge_dispatch = 0
        self._bridge_position = 0
        return self.bridge_groups

    def admit_topology(self, n, q, delta, inf, ref=None):
        return self.topology_gate.admit(self.state['episodes'], n, q, delta, inf, ref)

    def remember_topology(self, n, q, delta, inf, ref=None):
        self.topology_gate.remember(self.state['episodes'], n, q, delta, inf, ref)

    def select_episode(self, Ls, tilts, exclude_n=None):
        # Count dispatches, not completions, because run.py prefetches the
        # next episode before recording the current one. No double cold start.
        if self.bridge_groups:
            take = self._bridge_dispatch % 12 == 0
            self._bridge_dispatch += 1
            if take:
                for _ in range(len(self.bridge_groups)):
                    n = self.bridge_groups[self._bridge_position]
                    self._bridge_position = (self._bridge_position + 1) % len(self.bridge_groups)
                    if n != exclude_n and n in Ls and n in tilts:
                        return n, BRIDGE_OP, self._sample_params(BRIDGE_OP), get_regime(n, Ls[n], tilts[n])''')
insert('            bf_cap = 0.22 if bf_zero else 1.0', '''            # v17: reclaim some inactive brick share for structural trials;
            # no redistribution when no validated bridge groups are available.
            bf_cap = (0.10 if self.bridge_groups else 0.22) if bf_zero else 1.0''')
insert('                floors[i] = 0.015\n                ceils[i] = 0.035','''                floors[i] = 0.0075 if self.bridge_groups else 0.015
                ceils[i] = 0.0175 if self.bridge_groups else 0.035''')
insert('LEARNER-v13', 'LEARNER-v17')
compile(q,str(src),'exec')
(H/'self_learner.py').write_text(q,encoding='utf8')
(H/'self_learner.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),q.splitlines(True))),encoding='utf8')
print('base',hashlib.sha256(src.read_bytes()).hexdigest())

