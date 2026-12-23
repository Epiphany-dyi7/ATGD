import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from atgd.data import load, split_nodes
from atgd.utils import prox_operators
from summarize import records


class ReleaseTests(unittest.TestCase):
    def test_stratified_split(self):
        labels = np.arange(100) % 2
        split = split_nodes(labels, 10, None)
        self.assertEqual([len(i) for i in split.values()], [10, 10, 80])
        np.testing.assert_array_equal(split['train'], split_nodes(labels, 10, None)['train'])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(100))

    def test_target_overlap(self):
        with self.assertRaises(ValueError):
            split_nodes(np.arange(4), 1, ([1], [2], [1]))

    def test_offline_cache(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                load('cora', 'clean', 0, root, True)
            (Path(root) / 'cora.npz').write_bytes(b'invalid input')
            with self.assertRaisesRegex(ValueError, 'Input changed'):
                load('cora', 'clean', 0, root, True)

    def test_proximal_operators(self):
        d = torch.diag(torch.tensor([2., 0.25]))
        expected = torch.diag(torch.tensor([1.5, 0.]))
        torch.testing.assert_close(prox_operators.prox_l1(d, 0.5), expected)
        torch.testing.assert_close(prox_operators.prox_nuclear(d, 0.5), expected)

    def test_results(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / 'toy/clean0'
            folder.mkdir(parents=True)
            cli = dict(dataset='toy', attack='clean', budget=0, epochs=2, seeds=[1, 2])
            (folder / 'config.json').write_text(json.dumps(dict(cli=cli)))
            for seed in cli['seeds']:
                run = folder / f'seed{seed}'
                run.mkdir()
                (run / 'result.json').write_text(json.dumps(dict(seed=seed, test_pct=seed*10)))
            summary = dict(n=2, mean_pct=15, std_pct=5, ddof=0)
            (folder / 'summary.json').write_text(json.dumps(summary))
            self.assertEqual(list(records(Path(root)))[0][-2:], ['15.0000', '5.0000'])
            summary['n'] = 3
            (folder / 'summary.json').write_text(json.dumps(summary))
            with self.assertRaises(ValueError):
                list(records(Path(root)))
