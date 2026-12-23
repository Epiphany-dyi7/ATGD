"""Exercise all new branches through a complete CPU train/validation/test cycle."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
import warnings

import torch

from atgd.model import ATGD
from atgd.data import load, split_nodes
from atgd.utils import ProxOperators


class VariantTests(unittest.TestCase):
    def test_training(self):
        torch.set_num_threads(2)
        a, x, y, *_ = load('toy', 'clean', 0, '.', True)
        split = split_nodes(y, 1, None)
        adj, x, y = torch.Tensor(a.toarray()), torch.Tensor(x), torch.LongTensor(y)
        settings = [dict(variant=v) for v in ('full', 'no-tsm', 'single', 'similarity', 'gat', 'graphsage')]
        settings += [dict(fusion=f) for f in ('equal', 'dense-mean', 'edge-mean')]
        settings += [dict(mapping='off'), dict(mapping='exp'), dict(recon_k=1., gate_c=0.)]
        for branch in settings:
            with self.subTest(branch=branch), redirect_stdout(StringIO()):
                torch.manual_seed(10)
                params = SimpleNamespace(hidden=16, num_class=2, dropout=.5, lr=.01, weight_decay=.0005,
                    lr_adj=.01, lambda_1=.0005, lambda_2=1.5, lambda_alpha=.01, symmetric=False,
                    epochs=1, outer_steps=1, inner_steps=2, debug=False, only_gcn=False, **branch)
                model = ATGD(None, params, 'cpu', 2)
                model.fit(x, adj, y, split['train'], split['val'])
                self.assertTrue(0 <= model.test(x, y, split['test']) <= 1)
                self.assertTrue(all(w.isfinite().all() for w in model.model.parameters()))

    def test_svd_modes(self):
        op = ProxOperators()
        a = torch.eye(501)
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter('always')
            legacy = op.prox_nuclear(a, .015)
            self.assertEqual(op.fallback_count, 1)
            self.assertIn('Legacy SVD fallback', str(log[0].message))
        torch.testing.assert_close(legacy, a * (1 - .015 / a.norm()))
        corrected = op.prox_transposed(a, .015)
        self.assertEqual(corrected.shape, a.shape)
        self.assertTrue(corrected.isfinite().all())
        self.assertFalse(torch.allclose(corrected, legacy))
