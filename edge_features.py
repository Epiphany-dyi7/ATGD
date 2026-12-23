"""Export observed-edge features for a transparent Fig. 4-style comparison."""
import argparse
import csv
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp

from atgd.data import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', type=int, choices=range(5, 26, 5), required=True)
    parser.add_argument('--seed', type=int, default=10)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('results/features'))
    args = parser.parse_args()
    clean = load('cora', 'clean', 0, 'data', args.offline)[0]
    observed, x, *_ = load('cora', 'meta', args.budget/100, 'data', args.offline)
    graph = nx.from_scipy_sparse_array(observed)
    centrality = nx.edge_betweenness_centrality(graph, k=50, seed=args.seed)
    i, j = sp.triu(observed, k=1).nonzero()
    left, right = x[i].astype(float), x[j].astype(float)
    den = np.linalg.norm(left, axis=1)*np.linalg.norm(right, axis=1)
    cosine = (left * right).sum(1)/np.maximum(den, 1e-12)
    distance = np.linalg.norm(left-right, axis=1)
    aa = nx.adamic_adar_index(graph, list(zip(i, j)))
    groups = np.where(np.asarray(clean[i, j]).ravel() > 0, 'retained', 'inserted')
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / f'cora_meta{args.budget}_seed{args.seed}.csv'
    with path.open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source','target','group','adamic_adar','betweenness','cosine','l2'])
        for (u, v, score), group, cos, dist in zip(aa, groups, cosine, distance, strict=True):
            writer.writerow([u, v, group, score, centrality[u, v], cos, dist])
    print(path, 'inserted', sum(groups == 'inserted'), 'retained', sum(groups == 'retained'))


if __name__ == '__main__':
    main()
