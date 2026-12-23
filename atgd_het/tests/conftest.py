"""Small deterministic graph fixtures for the ATGD-Het integration tests."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from atgd_het.topology import compute_topology_features


def ring_adjacency(num_nodes: int) -> sp.csr_matrix:
    """Return a connected, binary, undirected ring without self-loops."""

    rows = []
    cols = []
    for node in range(num_nodes):
        neighbour = (node + 1) % num_nodes
        rows.extend((node, neighbour))
        cols.extend((neighbour, node))
    values = np.ones(len(rows), dtype=np.float32)
    adjacency = sp.csr_matrix((values, (rows, cols)), shape=(num_nodes, num_nodes))
    adjacency.sum_duplicates()
    adjacency.sort_indices()
    return adjacency


def write_deeprobust_npz(
    path: Path,
    adjacency: sp.csr_matrix,
    features: sp.csr_matrix,
    labels: np.ndarray,
) -> None:
    """Write the sparse NPZ fields consumed by ``load_deeprobust_npz``."""

    adjacency = adjacency.tocsr()
    features = features.tocsr()
    np.savez(
        str(path),
        adj_data=adjacency.data,
        adj_indices=adjacency.indices,
        adj_indptr=adjacency.indptr,
        adj_shape=np.asarray(adjacency.shape, dtype=np.int64),
        attr_data=features.data,
        attr_indices=features.indices,
        attr_indptr=features.indptr,
        attr_shape=np.asarray(features.shape, dtype=np.int64),
        labels=np.asarray(labels, dtype=np.int64),
    )


@pytest.fixture
def protocol_files(tmp_path: Path) -> Dict[str, object]:
    """Synthetic DeepRobust graph plus a two-flip MetaAttack-style artifact."""

    num_nodes = 60
    adjacency = ring_adjacency(num_nodes)
    labels = np.arange(num_nodes, dtype=np.int64) % 2
    feature_rows = np.arange(num_nodes, dtype=np.int64)
    feature_cols = np.arange(num_nodes, dtype=np.int64) % 6
    features = sp.csr_matrix(
        (
            np.ones(num_nodes, dtype=np.float32),
            (feature_rows, feature_cols),
        ),
        shape=(num_nodes, 6),
    )

    dataset_path = tmp_path / "synthetic_graph.npz"
    write_deeprobust_npz(dataset_path, adjacency, features, labels)

    attacked = adjacency.tolil(copy=True)
    attacked[0, 1] = 0.0
    attacked[1, 0] = 0.0
    attacked[0, 2] = 1.0
    attacked[2, 0] = 1.0
    attacked = attacked.tocsr()
    attacked.eliminate_zeros()
    attacked.sort_indices()
    attack_path = tmp_path / "synthetic_meta_adj_0.03.npz"
    sp.save_npz(str(attack_path), attacked)

    return {
        "adjacency": adjacency,
        "attacked": attacked,
        "labels": labels,
        "features": features,
        "dataset_path": dataset_path,
        "attack_path": attack_path,
        "manifest_path": tmp_path / "split_seed7.json",
    }


@pytest.fixture
def tiny_graph_tensors() -> Dict[str, object]:
    """Tiny tensors shared by model and training integration tests."""

    num_nodes = 12
    adjacency = ring_adjacency(num_nodes)
    topology = compute_topology_features(adjacency)
    generator = torch.Generator().manual_seed(23)
    features = torch.randn(num_nodes, 5, generator=generator)
    labels = torch.arange(num_nodes, dtype=torch.long) % 2
    return {
        "adjacency": adjacency,
        "dense_adjacency": torch.from_numpy(adjacency.toarray()).float(),
        "edge_index": torch.from_numpy(topology.edge_index).long(),
        "topology_features": torch.from_numpy(topology.edge_attr).float(),
        "topology": topology,
        "features": features,
        "labels": labels,
        "train_index": torch.tensor([0, 1, 4, 5], dtype=torch.long),
        "valid_index": torch.tensor([2, 3, 6, 7], dtype=torch.long),
    }
