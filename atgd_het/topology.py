"""Heterophily-safe structural features for the original ATGD TSM.

The original implementation constructs ``E x N`` neighbour masks.  The graph
used by WGTL is sparse, so sorted CSR neighbour intersections give the exact
Jaccard and Adamic--Adar terms without materialising those masks.  The remaining
features describe endpoint structural roles and PageRank; none assumes that a
genuine edge must connect equal labels or similar node attributes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp


TOPOLOGY_FEATURE_NAMES: Tuple[str, ...] = (
    "jaccard",
    "adamic_adar_log1p",
    "endpoint_degree_sum_log1p",
    "inverse_sqrt_degree_load",
    "endpoint_degree_ratio_similarity",
    "scaled_pagerank_product_log1p",
    "inverse_scaled_pagerank_product_log1p",
)


@dataclass(frozen=True)
class TopologyStats:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, features: np.ndarray) -> np.ndarray:
        return ((features - self.mean) / self.scale).astype(np.float32, copy=False)


@dataclass(frozen=True)
class TopologyFeatureSet:
    edge_index: np.ndarray
    edge_attr: np.ndarray
    raw_edge_attr: np.ndarray
    pagerank: np.ndarray
    degree: np.ndarray
    stats: TopologyStats


def canonical_edge_index(adjacency: sp.spmatrix) -> np.ndarray:
    """Return each undirected, non-self edge once as a ``[2, E]`` array."""

    upper = sp.triu(adjacency.tocsr(), k=1).tocoo()
    order = np.lexsort((upper.col, upper.row))
    return np.vstack((upper.row[order], upper.col[order])).astype(np.int64)


def _validate_pairs(pairs: np.ndarray, num_nodes: int) -> np.ndarray:
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[0] != 2:
        raise ValueError("pairs must have shape [2, num_pairs]")
    if pairs.size:
        if int(pairs.min()) < 0 or int(pairs.max()) >= num_nodes:
            raise ValueError("pair endpoint is outside the graph")
        if np.any(pairs[0] == pairs[1]):
            raise ValueError("self-pairs are not supported")
    return pairs


def fixed_step_pagerank(
    adjacency: sp.spmatrix,
    *,
    damping: float = 0.85,
    steps: int = 30,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """Deterministic PageRank for the symmetrised experiment graph."""

    adjacency = adjacency.tocsr().astype(np.float64)
    n = adjacency.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    inverse = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - damping) / n
    for _ in range(steps):
        dangling = rank[degree == 0].sum()
        next_rank = teleport + damping * (
            adjacency.T.dot(rank * inverse) + dangling / n
        )
        if np.abs(next_rank - rank).sum() <= tolerance:
            rank = next_rank
            break
        rank = next_rank
    total = rank.sum()
    return rank / total if total > 0 else np.full(n, 1.0 / n)


def _intersection_terms(
    indices: np.ndarray,
    indptr: np.ndarray,
    degree: np.ndarray,
    left: int,
    right: int,
) -> Tuple[int, float]:
    a = indices[indptr[left] : indptr[left + 1]]
    b = indices[indptr[right] : indptr[right + 1]]
    ia = 0
    ib = 0
    common = 0
    adamic = 0.0
    while ia < a.size and ib < b.size:
        av = int(a[ia])
        bv = int(b[ib])
        if av == bv:
            common += 1
            adamic += 1.0 / np.log(max(float(degree[av]), 2.0))
            ia += 1
            ib += 1
        elif av < bv:
            ia += 1
        else:
            ib += 1
    return common, adamic


def pair_topology_features(
    adjacency: sp.spmatrix,
    pairs: np.ndarray,
    *,
    pagerank: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute seven features for existing edges or sampled non-edges."""

    adjacency = adjacency.tocsr(copy=True)
    adjacency.sort_indices()
    pairs = _validate_pairs(pairs, adjacency.shape[0])
    degree = np.diff(adjacency.indptr).astype(np.float64)
    if pagerank is None:
        pagerank = fixed_step_pagerank(adjacency)
    pagerank = np.asarray(pagerank, dtype=np.float64).reshape(-1)
    if pagerank.size != adjacency.shape[0]:
        raise ValueError("pagerank length does not match adjacency")

    count = pairs.shape[1]
    result = np.empty((count, len(TOPOLOGY_FEATURE_NAMES)), dtype=np.float64)
    scaled_rank = pagerank * max(adjacency.shape[0], 1)
    eps = 1e-8
    for position, (left, right) in enumerate(zip(pairs[0], pairs[1])):
        left = int(left)
        right = int(right)
        common, adamic = _intersection_terms(
            adjacency.indices, adjacency.indptr, degree, left, right
        )
        du = degree[left]
        dv = degree[right]
        union = du + dv - common
        jaccard = common / union if union > 0 else 0.0
        max_degree = max(du, dv, 1.0)
        degree_similarity = 1.0 - abs(du - dv) / max_degree
        rank_product = max(scaled_rank[left] * scaled_rank[right], eps)
        result[position] = (
            jaccard,
            np.log1p(adamic),
            np.log1p(du + dv),
            1.0 / np.sqrt(max((du + 1.0) * (dv + 1.0), eps)),
            degree_similarity,
            np.log1p(rank_product),
            np.log1p(1.0 / rank_product),
        )
    return result.astype(np.float32), pagerank, degree.astype(np.float32)


def fit_topology_stats(raw_features: np.ndarray) -> TopologyStats:
    raw_features = np.asarray(raw_features, dtype=np.float32)
    if raw_features.ndim != 2 or raw_features.shape[1] != len(TOPOLOGY_FEATURE_NAMES):
        raise ValueError("raw_features must have shape [num_pairs, 7]")
    if raw_features.shape[0] == 0:
        mean = np.zeros(raw_features.shape[1], dtype=np.float32)
        scale = np.ones(raw_features.shape[1], dtype=np.float32)
    else:
        mean = raw_features.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = raw_features.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-6] = 1.0
    return TopologyStats(mean=mean, scale=scale)


def compute_topology_features(adjacency: sp.spmatrix) -> TopologyFeatureSet:
    edge_index = canonical_edge_index(adjacency)
    raw, pagerank, degree = pair_topology_features(adjacency, edge_index)
    stats = fit_topology_stats(raw)
    return TopologyFeatureSet(
        edge_index=edge_index,
        edge_attr=stats.transform(raw),
        raw_edge_attr=raw,
        pagerank=pagerank,
        degree=degree,
        stats=stats,
    )


def sample_synthetic_non_edges(
    adjacency: sp.spmatrix,
    count: int,
    *,
    seed: int,
    degree_matched_fraction: float = 0.5,
    pagerank: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample reproducible, structurally hard synthetic edge additions.

    For the matched fraction, an observed edge is sampled first and each
    synthetic endpoint is drawn from the same joint log-degree/PageRank role
    bucket as the corresponding observed endpoint.  Thus the negative set
    matches the *pairwise* structural-role distribution of genuine observed
    edges instead of being separable merely by degree.  The remaining fraction
    is uniform and prevents the scorer from overfitting to those buckets.

    ``degree_matched_fraction`` is retained as an API-compatible name; it now
    controls joint degree-and-PageRank role matching.
    """

    if count < 0:
        raise ValueError("count must be non-negative")
    if not 0.0 <= degree_matched_fraction <= 1.0:
        raise ValueError("degree_matched_fraction must lie in [0, 1]")
    adjacency = adjacency.tocsr()
    n = adjacency.shape[0]
    if count == 0:
        return np.empty((2, 0), dtype=np.int64)
    if n < 2:
        raise ValueError("at least two nodes are required")
    rng = np.random.default_rng(seed)
    degree = np.diff(adjacency.indptr)
    degree_bucket = np.minimum(
        np.floor(np.log2(degree + 1)).astype(np.int64), 16
    )
    if pagerank is None:
        pagerank = fixed_step_pagerank(adjacency)
    pagerank = np.asarray(pagerank, dtype=np.float64).reshape(-1)
    if pagerank.size != n:
        raise ValueError("pagerank length does not match adjacency")
    # Rank-based bins are stable when PageRank values are tiny and avoid empty
    # bins caused by fixed numeric thresholds.  Stable sorting makes ties and
    # therefore sampling fully reproducible.
    rank_order = np.argsort(pagerank, kind="mergesort")
    pagerank_bucket = np.empty(n, dtype=np.int64)
    pagerank_bucket[rank_order] = np.minimum(
        (np.arange(n, dtype=np.int64) * 8) // max(n, 1), 7
    )
    role_key = degree_bucket * 8 + pagerank_bucket
    role_nodes = {
        value: np.flatnonzero(role_key == value) for value in np.unique(role_key)
    }
    observed_edges = canonical_edge_index(adjacency).T
    selected = set()
    attempts = 0
    max_attempts = max(1000, 100 * count)
    while len(selected) < count and attempts < max_attempts:
        attempts += 1
        if observed_edges.size and rng.random() < degree_matched_fraction:
            template = observed_edges[int(rng.integers(0, observed_edges.shape[0]))]
            if rng.random() < 0.5:
                template = template[::-1]
            left_candidates = role_nodes[int(role_key[int(template[0])])]
            right_candidates = role_nodes[int(role_key[int(template[1])])]
            left = int(
                left_candidates[int(rng.integers(0, left_candidates.size))]
            )
            right = int(
                right_candidates[int(rng.integers(0, right_candidates.size))]
            )
        else:
            left = int(rng.integers(0, n))
            right = int(rng.integers(0, n))
        if left == right:
            continue
        u, v = (left, right) if left < right else (right, left)
        if (u, v) in selected or adjacency[u, v] != 0:
            continue
        selected.add((u, v))
    if len(selected) != count:
        raise RuntimeError(f"sampled {len(selected)} of {count} requested non-edges")
    pairs = np.asarray(sorted(selected), dtype=np.int64)
    return pairs.T
