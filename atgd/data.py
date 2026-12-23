"""Public inputs in the formats used by DeepRobust 0.2.11."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import train_test_split

EXPECTED = json.loads(Path(__file__).with_name('inputs.json').read_bytes())
RAW = "https://raw.githubusercontent.com/"
PRO = RAW + "ChandlerBang/Pro-GNN/master/"
META = RAW + "danielzuegner/gnn-meta-attack/master/data/"


def load(name, attack, budget, root, offline):
    hashes = {}

    def fetch(base, filename):
        path = Path(root) / filename
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(base + filename, timeout=90) as response:
                content = response.read()
            if not content.startswith(b'PK' if filename.endswith('.npz') else b'{'):
                raise ValueError(f"Unexpected response for {filename}")
            tmp = path.with_suffix('.part')
            tmp.write_bytes(content)
            tmp.replace(path)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[filename] != EXPECTED[filename]:
            raise ValueError(f"Input changed: {path}. Check provenance against atgd/inputs.json")
        return path

    if name == 'toy':
        y = np.arange(80) % 2
        a = sp.diags([np.ones(79)] * 2, [-1, 1], format='csr')
        return a, np.eye(2)[y], y, None, hashes, 0

    with np.load(fetch(META, name + '.npz'), allow_pickle=False) as z:
        def csr(key):
            return sp.csr_matrix(tuple(z[key + '_' + k] for k in ('data', 'indices', 'indptr')),
                                 shape=tuple(z[key + '_shape']))
        a = csr('adj')
        x = csr('attr') if 'attr_data' in z else sp.eye(a.shape[0], format='csr')
        y = z['labels']
    a = (a + a.T).astype(bool).astype('float32')
    a.setdiag(0)
    a.eliminate_zeros()
    _, component = sp.csgraph.connected_components(a)
    keep = np.flatnonzero(component == np.bincount(component).argmax())
    a, x, y = a[keep][:, keep], x[keep].toarray(), y[keep]
    fixed = None
    flips = 0
    if attack != 'clean':
        filename = f'{name}_{attack}_adj_{budget}.npz'
        b = sp.load_npz(fetch(PRO + attack + '/', filename)).tocsr()
        b.eliminate_zeros()
        if (b.shape != a.shape or (b != b.T).nnz or b.diagonal().any()
                or not np.all(b.data == 1)):
            raise ValueError('Expected a binary symmetric loop-free graph matching the LCC')
        flips = sp.triu(a != b, k=1).nnz
        if not flips:
            raise ValueError('Perturbed graph is identical to clean graph')
        if attack == 'nettack':
            split = json.loads(fetch(PRO + 'splits/', name + '_prognn_splits.json').read_bytes())
            nodes = json.loads(fetch(PRO + 'nettack/', name + '_nettacked_nodes.json').read_bytes())
            targets = np.array(nodes['attacked_test_nodes'])
            fixed = np.array(split['idx_train']), np.array(split['idx_val']), targets
            if not len(targets) or not np.isin(targets, split['idx_test']).all():
                raise ValueError('Targets outside benchmark test set')
            i, j = (a != b).nonzero()
            if not (np.isin(i, targets) | np.isin(j, targets)).all():
                raise ValueError('Unexpected non-target edge change')
        a = b
    return a, x, y, fixed, hashes, int(flips)


def split_nodes(y, seed, fixed):
    if fixed is None:
        rng = np.random.RandomState(seed)
        pool, test = train_test_split(np.arange(len(y)), test_size=.8, stratify=y, random_state=rng)
        train, val = train_test_split(pool, test_size=.5, stratify=y[pool], random_state=rng)
        fixed = train, val, test
    indices = np.concatenate(fixed)
    if len(np.unique(indices)) != len(indices) or indices.min() < 0 or indices.max() >= len(y):
        raise ValueError('Overlapping or invalid node indices')
    return dict(zip(('train', 'val', 'test'), fixed))
