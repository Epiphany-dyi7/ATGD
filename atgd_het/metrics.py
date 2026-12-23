"""Metrics for heterophilous structural-defense experiments.

All edge arrays use one canonical undirected edge per column (``u < v``).  This
avoids reporting a symmetric attack twice and makes attack budgets agree with
WGTL's ``int(rate * adj.sum() / 2)`` convention.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Union

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class EdgeLabelSet:
    """Canonical candidate edges and aligned binary attack labels.

    ``change_type`` is ``+1`` for an addition, ``-1`` for a deletion, and zero
    for an unchanged edge.
    """

    edge_index: np.ndarray
    labels: np.ndarray
    change_type: np.ndarray
    candidates: str
    positive_definition: str

    @property
    def num_edges(self) -> int:
        return int(self.labels.size)

    @property
    def num_positives(self) -> int:
        return int(np.count_nonzero(self.labels))


@dataclass(frozen=True)
class EdgeDetectionMetrics:
    roc_auc: float
    average_precision: float
    precision_at_budget: float
    recall_at_budget: float
    false_positive_rate_at_budget: float
    budget: int
    positives: int
    negatives: int
    ranking_defined: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EdgeRetentionMetrics:
    """Purification behavior split by normal same/cross-label edges."""

    clean_edges: int
    purified_edges: int
    clean_edge_retention: float
    clean_edge_precision: float
    homophilous_clean_edges: int
    heterophilous_clean_edges: int
    homophilous_clean_retention: float
    heterophilous_clean_retention: float
    homophilous_false_removal_rate: float
    heterophilous_false_removal_rate: float
    attack_additions: int
    attack_addition_retention: float
    attack_addition_removal: float
    attack_deletions: int
    deleted_clean_edge_recovery: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NodeClassificationMetrics:
    accuracy: float
    macro_f1: float
    micro_f1: float
    num_examples: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        values = values.numpy()
    return np.asarray(values)


def _canonical_upper(
    adjacency: sp.spmatrix,
    *,
    name: str,
    edge_threshold: float = 0.0,
    require_symmetric: bool = True,
) -> sp.csr_matrix:
    matrix = adjacency.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square; got shape {matrix.shape}.")
    if matrix.data.size and not np.all(np.isfinite(matrix.data)):
        raise ValueError(f"{name} contains NaN or infinity.")
    if np.count_nonzero(matrix.diagonal()) != 0:
        raise ValueError(f"{name} contains self-loops.")
    if require_symmetric and (matrix != matrix.T).nnz != 0:
        raise ValueError(f"{name} is not symmetric.")
    if matrix.nnz:
        matrix.data = (matrix.data > float(edge_threshold)).astype(np.int8)
        matrix.eliminate_zeros()
    return sp.triu(matrix, k=1, format="csr")


def _lookup_edges(matrix: sp.csr_matrix, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    if rows.size == 0:
        return np.empty(0, dtype=np.int8)
    values = matrix[rows, cols]
    if hasattr(values, "A1"):
        values = values.A1
    return np.asarray(values).reshape(-1)


def _edge_arrays(matrix: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = matrix.nonzero()
    return rows.astype(np.int64, copy=False), cols.astype(np.int64, copy=False)


def make_edge_labels(
    clean_adjacency: sp.spmatrix,
    attacked_adjacency: sp.spmatrix,
    *,
    candidates: str = "attacked",
) -> EdgeLabelSet:
    """Create labels aligned with canonical edge candidates.

    Candidate modes:

    - ``attacked``: all observed attacked edges; additions are positive.  This
      is the appropriate set for evaluating an edge-removal gate.
    - ``clean``: all clean edges; deleted edges are positive.
    - ``union``: the union of both graphs; every addition or deletion is
      positive.
    """

    clean = _canonical_upper(clean_adjacency, name="clean adjacency")
    attacked = _canonical_upper(attacked_adjacency, name="attacked adjacency")
    if clean.shape != attacked.shape:
        raise ValueError(
            f"Clean shape {clean.shape} and attacked shape {attacked.shape} differ."
        )

    if candidates == "attacked":
        candidate = attacked
        positive_definition = "addition"
    elif candidates == "clean":
        candidate = clean
        positive_definition = "deletion"
    elif candidates == "union":
        candidate = (clean + attacked).tocsr()
        if candidate.nnz:
            candidate.data[:] = 1
        positive_definition = "flip"
    else:
        raise ValueError("candidates must be one of {'attacked', 'clean', 'union'}.")

    rows, cols = _edge_arrays(candidate)
    in_clean = _lookup_edges(clean, rows, cols) > 0
    in_attacked = _lookup_edges(attacked, rows, cols) > 0
    change_type = np.zeros(rows.size, dtype=np.int8)
    change_type[np.logical_and(~in_clean, in_attacked)] = 1
    change_type[np.logical_and(in_clean, ~in_attacked)] = -1
    if candidates == "attacked":
        binary_labels = change_type == 1
    elif candidates == "clean":
        binary_labels = change_type == -1
    else:
        binary_labels = change_type != 0
    edge_index = np.vstack((rows, cols)).astype(np.int64, copy=False)
    return EdgeLabelSet(
        edge_index=edge_index,
        labels=binary_labels.astype(np.int8),
        change_type=change_type,
        candidates=candidates,
        positive_definition=positive_definition,
    )


# Explicit alias used in experiment code.
edge_attack_labels = make_edge_labels


def edge_homophily(adjacency: sp.spmatrix, node_labels: Any) -> float:
    """Fraction of canonical edges whose endpoint labels agree."""

    upper = _canonical_upper(adjacency, name="adjacency")
    rows, cols = _edge_arrays(upper)
    if rows.size == 0:
        return float("nan")
    labels = _to_numpy(node_labels).reshape(-1)
    if labels.size != upper.shape[0]:
        raise ValueError("node_labels length does not match adjacency size.")
    return float(np.mean(labels[rows] == labels[cols]))


def _safe_fraction(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def edge_retention_metrics(
    clean_adjacency: sp.spmatrix,
    attacked_adjacency: sp.spmatrix,
    purified_adjacency: sp.spmatrix,
    node_labels: Any,
    *,
    purified_edge_threshold: float = 0.0,
) -> EdgeRetentionMetrics:
    """Measure whether purification preserves normal heterophilous edges.

    ``purified_edge_threshold`` permits evaluation of a weighted/gated
    adjacency.  Clean and attacked inputs are treated as binary graphs.
    """

    clean = _canonical_upper(clean_adjacency, name="clean adjacency")
    attacked = _canonical_upper(attacked_adjacency, name="attacked adjacency")
    purified = _canonical_upper(
        purified_adjacency,
        name="purified adjacency",
        edge_threshold=purified_edge_threshold,
    )
    if clean.shape != attacked.shape or clean.shape != purified.shape:
        raise ValueError("Clean, attacked, and purified adjacencies must share a shape.")

    labels = _to_numpy(node_labels).reshape(-1)
    if labels.size != clean.shape[0]:
        raise ValueError("node_labels length does not match adjacency size.")

    clean_rows, clean_cols = _edge_arrays(clean)
    clean_retained_mask = _lookup_edges(purified, clean_rows, clean_cols) > 0
    same_label = labels[clean_rows] == labels[clean_cols]
    hom_count = int(np.count_nonzero(same_label))
    het_count = int(same_label.size - hom_count)
    hom_retained = int(np.count_nonzero(clean_retained_mask & same_label))
    het_retained = int(np.count_nonzero(clean_retained_mask & ~same_label))
    clean_retained = int(np.count_nonzero(clean_retained_mask))

    attack_labels = make_edge_labels(
        clean_adjacency, attacked_adjacency, candidates="union"
    )
    addition_mask = attack_labels.change_type == 1
    deletion_mask = attack_labels.change_type == -1
    union_rows, union_cols = attack_labels.edge_index
    in_purified = _lookup_edges(purified, union_rows, union_cols) > 0
    additions = int(np.count_nonzero(addition_mask))
    deletions = int(np.count_nonzero(deletion_mask))
    additions_retained = int(np.count_nonzero(in_purified & addition_mask))
    deletions_recovered = int(np.count_nonzero(in_purified & deletion_mask))

    purified_rows, purified_cols = _edge_arrays(purified)
    purified_is_clean = _lookup_edges(clean, purified_rows, purified_cols) > 0
    clean_precision = _safe_fraction(
        int(np.count_nonzero(purified_is_clean)), purified_rows.size
    )
    hom_retention = _safe_fraction(hom_retained, hom_count)
    het_retention = _safe_fraction(het_retained, het_count)
    addition_retention = _safe_fraction(additions_retained, additions)
    deletion_recovery = _safe_fraction(deletions_recovered, deletions)
    return EdgeRetentionMetrics(
        clean_edges=int(clean.nnz),
        purified_edges=int(purified.nnz),
        clean_edge_retention=_safe_fraction(clean_retained, int(clean.nnz)),
        clean_edge_precision=clean_precision,
        homophilous_clean_edges=hom_count,
        heterophilous_clean_edges=het_count,
        homophilous_clean_retention=hom_retention,
        heterophilous_clean_retention=het_retention,
        homophilous_false_removal_rate=(
            1.0 - hom_retention if np.isfinite(hom_retention) else float("nan")
        ),
        heterophilous_false_removal_rate=(
            1.0 - het_retention if np.isfinite(het_retention) else float("nan")
        ),
        attack_additions=additions,
        attack_addition_retention=addition_retention,
        attack_addition_removal=(
            1.0 - addition_retention
            if np.isfinite(addition_retention)
            else float("nan")
        ),
        attack_deletions=deletions,
        deleted_clean_edge_recovery=deletion_recovery,
    )


# A concise name for tables that focus on same/cross-label preservation.
homophily_retention = edge_retention_metrics


def edge_detection_metrics(
    scores: Any,
    labels: Union[EdgeLabelSet, Any],
    *,
    higher_is_attack: bool = True,
    budget: Optional[int] = None,
) -> EdgeDetectionMetrics:
    """Compute AUROC/AUPRC and top-budget attack-edge retrieval metrics.

    For a trust/keep score, pass ``higher_is_attack=False``.  At attack rate
    zero, AUROC and AUPRC are undefined and are returned as ``NaN`` rather than
    raising, so clean runs remain part of the same experiment pipeline.
    """

    score_array = _to_numpy(scores).astype(np.float64, copy=False).reshape(-1)
    if isinstance(labels, EdgeLabelSet):
        label_array = labels.labels.astype(np.int8, copy=False)
    else:
        label_array = _to_numpy(labels).astype(np.int8, copy=False).reshape(-1)
    if score_array.size != label_array.size:
        raise ValueError(
            f"Found {score_array.size} scores for {label_array.size} edge labels."
        )
    if score_array.size and not np.all(np.isfinite(score_array)):
        raise ValueError("Edge scores contain NaN or infinity.")
    if not np.all(np.logical_or(label_array == 0, label_array == 1)):
        raise ValueError("Edge labels must be binary (0/1).")
    if not higher_is_attack:
        score_array = -score_array

    positives = int(np.count_nonzero(label_array))
    negatives = int(label_array.size - positives)
    ranking_defined = positives > 0 and negatives > 0
    if ranking_defined:
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score
        except ImportError as exc:  # pragma: no cover
            raise ImportError("scikit-learn is required for edge ranking metrics.") from exc
        roc_auc = float(roc_auc_score(label_array, score_array))
        average_precision = float(average_precision_score(label_array, score_array))
    else:
        roc_auc = float("nan")
        average_precision = float("nan")

    if budget is None:
        budget = positives
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be non-negative.")
    selected_count = min(budget, score_array.size)
    if selected_count:
        order = np.argsort(-score_array, kind="mergesort")[:selected_count]
        true_positives = int(np.count_nonzero(label_array[order]))
        false_positives = selected_count - true_positives
        precision = float(true_positives / selected_count)
    else:
        true_positives = 0
        false_positives = 0
        precision = float("nan")
    recall = _safe_fraction(true_positives, positives)
    false_positive_rate = _safe_fraction(false_positives, negatives)
    return EdgeDetectionMetrics(
        roc_auc=roc_auc,
        average_precision=average_precision,
        precision_at_budget=precision,
        recall_at_budget=recall,
        false_positive_rate_at_budget=false_positive_rate,
        budget=selected_count,
        positives=positives,
        negatives=negatives,
        ranking_defined=ranking_defined,
    )


def node_classification_metrics(
    labels: Any, predictions: Any
) -> NodeClassificationMetrics:
    """Accuracy, Macro-F1, and Micro-F1 for one node split."""

    truth = _to_numpy(labels).astype(np.int64, copy=False).reshape(-1)
    predicted = _to_numpy(predictions)
    if predicted.ndim == 2:
        predicted = predicted.argmax(axis=1)
    predicted = predicted.astype(np.int64, copy=False).reshape(-1)
    if truth.size != predicted.size:
        raise ValueError("labels and predictions have different lengths.")
    if truth.size == 0:
        raise ValueError("Cannot evaluate an empty node split.")
    try:
        from sklearn.metrics import accuracy_score, f1_score
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scikit-learn is required for classification metrics.") from exc
    return NodeClassificationMetrics(
        accuracy=float(accuracy_score(truth, predicted)),
        macro_f1=float(f1_score(truth, predicted, average="macro", zero_division=0)),
        micro_f1=float(f1_score(truth, predicted, average="micro", zero_division=0)),
        num_examples=int(truth.size),
    )


def robustness_curve_auc(rates: Any, scores: Any) -> float:
    """Normalized trapezoidal area under a robustness-vs-attack-rate curve."""

    rate_array = _to_numpy(rates).astype(np.float64, copy=False).reshape(-1)
    score_array = _to_numpy(scores).astype(np.float64, copy=False).reshape(-1)
    if rate_array.size != score_array.size or rate_array.size < 2:
        raise ValueError("rates and scores need the same length of at least two.")
    if not np.all(np.isfinite(rate_array)) or not np.all(np.isfinite(score_array)):
        raise ValueError("rates and scores must be finite.")
    order = np.argsort(rate_array, kind="mergesort")
    sorted_rates = rate_array[order]
    if np.any(np.diff(sorted_rates) <= 0):
        raise ValueError("Attack rates must be unique.")
    width = float(sorted_rates[-1] - sorted_rates[0])
    if width <= 0:
        raise ValueError("Attack-rate range must be positive.")
    return float(np.trapz(score_array[order], sorted_rates) / width)


__all__ = [
    "EdgeDetectionMetrics",
    "EdgeLabelSet",
    "EdgeRetentionMetrics",
    "NodeClassificationMetrics",
    "edge_attack_labels",
    "edge_detection_metrics",
    "edge_homophily",
    "edge_retention_metrics",
    "homophily_retention",
    "make_edge_labels",
    "node_classification_metrics",
    "robustness_curve_auc",
]
