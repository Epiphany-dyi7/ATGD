"""Offline tests for sparse topology proxies and the fixed data protocol."""

from __future__ import annotations

import json

import numpy as np
import pytest
import scipy.sparse as sp

from atgd_het.data import load_wgtl_protocol, validate_attack
from atgd_het.topology import (
    TOPOLOGY_FEATURE_NAMES,
    canonical_edge_index,
    compute_topology_features,
    sample_synthetic_non_edges,
)


def _adjacency_from_edges(num_nodes: int, edges) -> sp.csr_matrix:
    rows = []
    cols = []
    for left, right in edges:
        rows.extend((left, right))
        cols.extend((right, left))
    return sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(num_nodes, num_nodes),
    )


def test_topology_features_are_exact_finite_and_canonical() -> None:
    adjacency = _adjacency_from_edges(
        6,
        [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (2, 5)],
    )
    result = compute_topology_features(adjacency)

    assert result.edge_index.shape == (2, 7)
    assert result.edge_attr.shape == (7, len(TOPOLOGY_FEATURE_NAMES))
    assert np.all(result.edge_index[0] < result.edge_index[1])
    assert np.array_equal(result.edge_index, canonical_edge_index(adjacency))
    assert np.isfinite(result.edge_attr).all()
    assert np.isfinite(result.raw_edge_attr).all()
    assert result.pagerank.sum() == pytest.approx(1.0)

    pair_position = np.flatnonzero(
        (result.edge_index[0] == 0) & (result.edge_index[1] == 1)
    ).item()
    # N(0)={1,2}, N(1)={0,2}: one common node over a union of three.
    assert result.raw_edge_attr[pair_position, 0] == pytest.approx(1.0 / 3.0)

    first = sample_synthetic_non_edges(adjacency, 4, seed=19)
    second = sample_synthetic_non_edges(adjacency, 4, seed=19)
    assert np.array_equal(first, second)
    assert np.all(first[0] < first[1])
    assert all(adjacency[int(u), int(v)] == 0 for u, v in first.T)


def test_role_matched_sampler_is_reproducible_canonical_and_nonedge() -> None:
    num_nodes = 32
    adjacency = _adjacency_from_edges(
        num_nodes, [(node, (node + 1) % num_nodes) for node in range(num_nodes)]
    )
    topology = compute_topology_features(adjacency)

    first = sample_synthetic_non_edges(
        adjacency,
        12,
        seed=101,
        degree_matched_fraction=1.0,
        pagerank=topology.pagerank,
    )
    second = sample_synthetic_non_edges(
        adjacency,
        12,
        seed=101,
        degree_matched_fraction=1.0,
        pagerank=topology.pagerank,
    )

    assert first.shape == (2, 12)
    assert np.array_equal(first, second)
    assert np.all(first[0] < first[1])
    assert np.unique(first, axis=1).shape[1] == first.shape[1]
    assert all(adjacency[int(u), int(v)] == 0 for u, v in first.T)


def test_protocol_reuses_split_and_audits_attack(protocol_files) -> None:
    protocol = load_wgtl_protocol(
        protocol_files["dataset_path"],
        protocol_files["manifest_path"],
        seed=7,
        attack_path=protocol_files["attack_path"],
        attack_budget=2,
    )

    assert protocol.graph.num_nodes == 60
    assert protocol.graph.num_edges == 60
    assert protocol.graph.num_features == 6
    assert protocol.attack.additions == 1
    assert protocol.attack.deletions == 1
    assert protocol.attack.flips == 2
    assert protocol.attack.budget_error == 0

    split = protocol.split
    assert (split.train.size, split.valid.size, split.test.size) == (6, 6, 48)
    combined = np.concatenate((split.train, split.valid, split.test))
    assert np.array_equal(np.sort(combined), np.arange(60))
    for indices in (split.train, split.valid, split.test):
        assert set(protocol.graph.labels[indices].tolist()) == {0, 1}

    with protocol_files["manifest_path"].open("r", encoding="utf-8") as handle:
        manifest_before = json.load(handle)
    reused = load_wgtl_protocol(
        protocol_files["dataset_path"],
        protocol_files["manifest_path"],
        seed=7,
        attack_path=protocol_files["attack_path"],
        attack_budget=2,
    )
    with protocol_files["manifest_path"].open("r", encoding="utf-8") as handle:
        manifest_after = json.load(handle)
    assert manifest_after == manifest_before
    assert np.array_equal(reused.split.train, split.train)
    assert reused.attack.attacked_sha256 == protocol.attack.attacked_sha256

    with pytest.raises(ValueError, match="budget mismatch"):
        validate_attack(
            protocol_files["adjacency"],
            protocol_files["attacked"],
            requested_budget=1,
        )
