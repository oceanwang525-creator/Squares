"""Optional CPU-only FamilyForge reference operators for Squares.

Reads only the reviewed Python sources at koboshchan/familyforge a74143e.
No PyTorch, worker, coordinator, input CSV lookup or network dependency.
Requires NumPy and SciPy already present in the Squares runtime.
"""
import ast
import dataclasses
import hashlib
from functools import lru_cache
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

REV = "a74143ec1a29aaf5ad0c3a04187c1c1ae79bea5b"
_HASHES = {
    "motif_miner": "2256d251c8bb66a69060ceef4f95d0bc80c70fadf9851a1e74549be0e33a41a9",
    "konig_splice": "3a95cfef9705b0e961a063de68dea565a759d91cced5a9ea7bc94c3d7048b2ec",
    "family_search": "db6e5ea639d7cd64b4b31be3c3a50a0bc8082c45671e9769d0de4e8335644827",
}
FAMILIES = ("motif_step_surgical", "motif_param_evolve", "cross_elite_graft", "motif_shell_peel")
_KEEP = {
    "konig_splice": {"half_extent_np","box_0L_np","center_box_np","sat_pair_overlaps",
                     "_witness_box_2d","max_count_crop_origin","drop_excess_smart","compact_k_subset"},
    "motif_miner": {"ClusterMotif","PackingMotif","_fold_angle_rad","_center_and_measure_np",
                    "_apply_d4_np","_cluster_grid_lines","extract_packing_motif","_collect_donors_for_n",
                    "_adjust_exact_count_np","_peel_one_shell_step","_pad_one_shell_step",
                    "gen_motif_shell_peel","gen_motif_step_surgical","gen_motif_param_evolve"},
    "family_search": {"_normalize_parent","gen_cross_elite_graft"},
}


class _LocalBindings(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        # Subset helpers are already bound in our local namespace.
        if node.level != 1 or node.module != 'konig_splice':
            raise ValueError("Unexpected operator dependency")
        return None


@lru_cache(maxsize=3)
def _compiled(module, path, data):
    # Cache compilation only. Re-check sources and rebind donors on each job.
    keep = _KEEP[module]
    tree = ast.parse(data, filename=str(path))
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef,ast.FunctionDef))
                and node.name in keep]
    if len(selected) != len(keep):
        raise ValueError(f"Incomplete FamilyForge module {module}")
    for node in selected:
        if node.name.startswith("gen_"):
            # Keep the CPU constructors and the original count adjustment.
            # Return directly before conversion to Torch and final redundant
            # whole-layout symmetry (graft). Center in float64 below.
            stop = next(i for i,line in enumerate(node.body)
                        if any(isinstance(t,ast.Name) and t.id == 'torch'
                               for t in ast.walk(line)))
            node.body = node.body[:stop] + ast.parse("return out, genomes").body
    tree.body = ast.parse("from __future__ import annotations").body + selected
    for node in selected:
        _LocalBindings().visit(node)
    return compile(tree, str(path), "exec", dont_inherit=True)


def _bind(source_root, gs):
    folder = Path(source_root) / "python" / "familyforge"
    env = dict(__name__=__name__, np=np, math=math, cKDTree=cKDTree,
               dataclass=dataclasses.dataclass)
    for module in _KEEP:
        path = folder / (module + ".py")
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != _HASHES[module]:
            raise ValueError(f"Unexpected FamilyForge source {path}. Require revision {REV}")
        exec(_compiled(module, path, data), env)
    collect = env["_collect_donors_for_n"]
    env["_collect_donors_for_n"] = lambda n, parents: collect(n, parents, gs)
    return {name:env["gen_" + name] for name in FAMILIES}


class PyBridge:
    def __init__(self, source_root, gs, Ls):
        self.gs, self.Ls = gs, Ls
        self.functions = _bind(source_root, gs)

    def generate(self, n, family, count, seed, parents=()):
        if family not in self.functions or not 25 <= n <= 1000 or not 1 <= count <= 128:
            raise ValueError("Invalid family, target or count")
        source = [] if parents is None else list(parents)
        if family == "cross_elite_graft" and len(source) < 2:
            source += [self.gs[k] for k in (n+1,n-1,n) if k in self.gs]
        if family == "cross_elite_graft" and sum(len(q)>=n-4 for q in source) < 2:
            raise ValueError("Missing graft parents")
        for q in source:
            if q.shape != (len(q),3) or not np.isfinite(q).all():
                raise ValueError("Invalid parent")
        raw,_ = self.functions[family](n,float(self.Ls[n]),count,None,seed=int(seed),
                                       parent_layouts=source)
        a = np.asarray(raw, dtype=np.float64)
        if a.shape != (count,n,3) or not np.isfinite(a).all() or np.abs(a).max() > 1000:
            raise ValueError("Invalid FamilyForge output")
        t = a[:,:,2]
        h = ((np.abs(np.cos(t)) + np.abs(np.sin(t))) * .5)[:,:,None]
        xy = a[:,:,:2]
        xy -= ((xy+h).max(axis=1,keepdims=True)+(xy-h).min(axis=1,keepdims=True)) * .5
        return a
