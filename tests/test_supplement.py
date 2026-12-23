"""Offline checks for supplementary data, controls and model adapters."""
import json
from pathlib import Path
import sys
import unittest
import logging

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
SUP = ROOT / 'supplementary_experiments'
sys.path[:0] = [str(ROOT/'research'), str(SUP/'stable_matched'), str(SUP/'benchmarks')]
import runtime as rt
import run_matched as stable
import run_pubmed_ablation as pub


class SupplementTests(unittest.TestCase):
    def test_stable_protocols(self):
        settings = json.loads((SUP/'stable_matched/settings.json').read_text())
        self.assertEqual(set(settings), {'cora', 'citeseer'})
        for dataset, ks in [('cora', [1,7,7]), ('citeseer', [3,5,5])]:
            self.assertEqual([settings[dataset][k]['k'] for k in ('clean','meta15','meta25')], ks)

    def test_stable_embeddings(self):
        a = sp.diags([np.ones(11)]*2, [-1,1], shape=(12,12), format='csr')
        x = torch.randn(1,12,6)
        z, _ = stable.get_contrastive_emb(logging.getLogger('test'), a, x, a-a, .001, 0, 2, 2)
        self.assertEqual(tuple(z.shape), (1,12,512))
        self.assertTrue(torch.isfinite(z).all())

    def test_sparse_ablation(self):
        a = sp.diags([np.ones(11)]*2, [-1,1], shape=(12,12), format='csr', dtype=np.float32)
        x = np.random.default_rng(1).normal(size=(12,6)).astype(np.float32)
        graph = pub.base.SparseGraph(a, sp.csr_matrix(x))
        pub.check_equivalence(graph, pub.base.as_tensor(x), 3)

    def test_channels(self):
        v = torch.tensor([0.3])
        torch.testing.assert_close(rt.AlphaOverride('fixed_noreg')(v), torch.tensor([0.5]))
        torch.testing.assert_close(rt.AlphaOverride('direct_dense')(v), v)
        self.assertEqual(rt.args_for('citeseer', 1, mode='fixed_noreg').lambda_alpha, 0)
