"""Data and evaluation-protocol utilities for ATGD on WGTL graphs.

The module deliberately does not import WGTL or DeepRobust.  It understands the
NPZ layout used by DeepRobust datasets and the standard SciPy sparse NPZ layout
used by WGTL's attacked adjacency matrices.

The public entry point for experiments is :func:`load_wgtl_protocol`.  Lower
level functions are exposed so that loaders, attacks, and split manifests can be
tested independently.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp


PathLike = Union[str, os.PathLike]
SPLIT_MANIFEST_VERSION = 1


@dataclass(frozen=True)
class GraphData:
    """A processed, node-aligned graph loaded from a DeepRobust NPZ file."""

    adjacency: sp.csr_matrix
    features: Optional[sp.csr_matrix]
    labels: np.ndarray
    node_ids: np.ndarray
    source_path: str
    source_sha256: str
    fingerprint: str
    metadata: Dict[str, Any]

    @property
    def num_nodes(self) -> int:
        return int(self.adjacency.shape[0])

    @property
    def num_edges(self) -> int:
        """Number of logical undirected edges (self-loops are excluded)."""

        return int(sp.triu(self.adjacency, k=1).nnz)

    @property
    def num_features(self) -> int:
        return 0 if self.features is None else int(self.features.shape[1])

    @property
    def num_classes(self) -> int:
        return int(np.unique(self.labels).size)


@dataclass(frozen=True)
class SplitIndices:
    """Fixed train/validation/test node indices."""

    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    seed: int
    ratios: Tuple[float, float, float]
    manifest_path: str
    labels_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train": self.train.tolist(),
            "valid": self.valid.tolist(),
            "test": self.test.tolist(),
            "seed": self.seed,
            "ratios": list(self.ratios),
            "manifest_path": self.manifest_path,
            "labels_sha256": self.labels_sha256,
        }


@dataclass(frozen=True)
class AttackAudit:
    """Audit of the canonical undirected difference between two graphs."""

    clean_edges: int
    attacked_edges: int
    additions: int
    deletions: int
    flips: int
    actual_rate: float
    requested_rate: Optional[float]
    requested_budget: Optional[int]
    budget_error: Optional[int]
    clean_sha256: str
    attacked_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProtocolData:
    """Everything needed by one clean or attacked experiment run."""

    graph: GraphData
    split: SplitIndices
    attacked_adjacency: sp.csr_matrix
    attack: AttackAudit
    attack_path: Optional[str]


def file_sha256(path: PathLike, chunk_size: int = 1 << 20) -> str:
    """Hash a file without loading it entirely into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _update_hash_with_array(digest: "hashlib._Hash", array: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(array)
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(contiguous.tobytes())


def sparse_sha256(matrix: sp.spmatrix) -> str:
    """Return a deterministic hash of a sparse matrix's numeric contents."""

    csr = matrix.tocsr(copy=True)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    digest = hashlib.sha256()
    _update_hash_with_array(digest, np.asarray(csr.shape, dtype=np.int64))
    _update_hash_with_array(digest, csr.indptr.astype(np.int64, copy=False))
    _update_hash_with_array(digest, csr.indices.astype(np.int64, copy=False))
    _update_hash_with_array(digest, csr.data)
    return digest.hexdigest()


def labels_sha256(labels: np.ndarray) -> str:
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    digest = hashlib.sha256()
    _update_hash_with_array(digest, labels)
    return digest.hexdigest()


def _graph_fingerprint(
    adjacency: sp.csr_matrix,
    features: Optional[sp.csr_matrix],
    labels: np.ndarray,
    node_ids: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(sparse_sha256(adjacency).encode("ascii"))
    if features is not None:
        digest.update(sparse_sha256(features).encode("ascii"))
    else:
        digest.update(b"no-features")
    digest.update(labels_sha256(labels).encode("ascii"))
    _update_hash_with_array(digest, np.asarray(node_ids, dtype=np.int64))
    return digest.hexdigest()


def _coerce_labels(raw_labels: np.ndarray, num_nodes: int) -> np.ndarray:
    labels = np.asarray(raw_labels)
    if labels.ndim == 2:
        if labels.shape[0] != num_nodes:
            raise ValueError(
                f"Label matrix has {labels.shape[0]} rows, expected {num_nodes}."
            )
        labels = labels.argmax(axis=1)
    labels = labels.reshape(-1)
    if labels.size != num_nodes:
        raise ValueError(f"Found {labels.size} labels, expected {num_nodes}.")
    if not np.all(np.isfinite(labels)):
        raise ValueError("Labels contain NaN or infinity.")
    integer_labels = labels.astype(np.int64)
    if not np.array_equal(labels, integer_labels):
        raise ValueError("Labels must be integer-valued class identifiers.")
    if np.any(integer_labels < 0):
        raise ValueError("Labels must be non-negative.")
    return integer_labels


def _binary_csr(
    matrix: sp.spmatrix,
    *,
    symmetrize: bool,
    remove_self_loops: bool,
    name: str,
) -> sp.csr_matrix:
    csr = matrix.tocsr(copy=True)
    if csr.ndim != 2 or csr.shape[0] != csr.shape[1]:
        raise ValueError(f"{name} must be square; got shape {csr.shape}.")
    csr.sum_duplicates()
    csr.eliminate_zeros()
    if csr.data.size and not np.all(np.isfinite(csr.data)):
        raise ValueError(f"{name} contains NaN or infinity.")
    if csr.data.size and np.any(csr.data < 0):
        raise ValueError(f"{name} contains negative edge weights.")
    if symmetrize:
        csr = csr.maximum(csr.T).tocsr()
    if csr.nnz:
        csr.data = np.ones(csr.nnz, dtype=np.float32)
    if remove_self_loops and np.count_nonzero(csr.diagonal()) != 0:
        csr.setdiag(0)
        csr.eliminate_zeros()
    csr.sort_indices()
    return csr.astype(np.float32, copy=False)


def _validate_binary_adjacency(
    matrix: sp.spmatrix,
    *,
    name: str,
    expected_shape: Optional[Tuple[int, int]] = None,
    require_symmetric: bool = True,
    allow_self_loops: bool = False,
) -> sp.csr_matrix:
    csr = matrix.tocsr(copy=True)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    if csr.ndim != 2 or csr.shape[0] != csr.shape[1]:
        raise ValueError(f"{name} must be square; got shape {csr.shape}.")
    if expected_shape is not None and tuple(csr.shape) != tuple(expected_shape):
        raise ValueError(
            f"{name} has shape {csr.shape}; expected {tuple(expected_shape)}."
        )
    if csr.data.size and not np.all(np.isfinite(csr.data)):
        raise ValueError(f"{name} contains NaN or infinity.")
    if csr.data.size and not np.allclose(csr.data, 1.0, rtol=0.0, atol=1e-7):
        values = np.unique(csr.data)[:8]
        raise ValueError(f"{name} must be binary; found values {values.tolist()}.")
    if not allow_self_loops and np.count_nonzero(csr.diagonal()) != 0:
        raise ValueError(f"{name} contains self-loops.")
    if require_symmetric and (csr != csr.T).nnz != 0:
        raise ValueError(f"{name} is not symmetric.")
    if csr.nnz:
        csr.data = np.ones(csr.nnz, dtype=np.float32)
    csr.sort_indices()
    return csr.astype(np.float32, copy=False)


def _largest_component_nodes(adjacency: sp.csr_matrix) -> np.ndarray:
    count, component = sp.csgraph.connected_components(
        adjacency, directed=False, return_labels=True
    )
    if count <= 1:
        return np.arange(adjacency.shape[0], dtype=np.int64)
    sizes = np.bincount(component)
    # Match DeepRobust/WGTL's descending argsort tie behavior.
    keep_component = int(np.argsort(sizes)[::-1][0])
    return np.flatnonzero(component == keep_component).astype(np.int64)


def _read_optional_metadata(loader: Any) -> Dict[str, Any]:
    if "metadata" not in loader.files:
        return {}
    value = loader["metadata"]
    if value.ndim == 0:
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return {"npz_metadata": value.tolist() if isinstance(value, np.ndarray) else value}


def load_deeprobust_npz(
    path: PathLike,
    *,
    symmetrize: bool = True,
    largest_component: bool = True,
    remove_self_loops: bool = True,
) -> GraphData:
    """Load and preprocess a DeepRobust/WGTL dataset NPZ.

    The default preprocessing matches WGTL's ``CustomDataset(...,
    setting='nettack')``: take the undirected union, binarize, keep the largest
    connected component, and remove self-loops.  ``node_ids`` records the
    mapping back to rows in the unprocessed NPZ.
    """

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)

    with np.load(str(source), allow_pickle=False) as loader:
        required = {"adj_data", "adj_indices", "adj_indptr", "adj_shape", "labels"}
        missing = required.difference(loader.files)
        if missing:
            raise ValueError(
                f"{source} is not a DeepRobust sparse NPZ; missing {sorted(missing)}."
            )
        raw_shape = tuple(int(x) for x in np.asarray(loader["adj_shape"]).tolist())
        adjacency = sp.csr_matrix(
            (loader["adj_data"], loader["adj_indices"], loader["adj_indptr"]),
            shape=raw_shape,
        )
        labels = _coerce_labels(loader["labels"], raw_shape[0])

        attr_keys = {"attr_data", "attr_indices", "attr_indptr", "attr_shape"}
        present_attr_keys = attr_keys.intersection(loader.files)
        if present_attr_keys and present_attr_keys != attr_keys:
            missing_attr_keys = sorted(attr_keys.difference(loader.files))
            raise ValueError(
                f"Incomplete sparse feature encoding; missing {missing_attr_keys}."
            )
        if attr_keys.issubset(loader.files):
            attr_shape = tuple(
                int(x) for x in np.asarray(loader["attr_shape"]).tolist()
            )
            features: Optional[sp.csr_matrix] = sp.csr_matrix(
                (
                    loader["attr_data"],
                    loader["attr_indices"],
                    loader["attr_indptr"],
                ),
                shape=attr_shape,
                dtype=np.float32,
            )
        else:
            features = None
        metadata = _read_optional_metadata(loader)

    if features is not None and features.shape[0] != adjacency.shape[0]:
        raise ValueError(
            f"Feature matrix has {features.shape[0]} rows, expected {adjacency.shape[0]}."
        )
    if features is not None and features.data.size and not np.all(
        np.isfinite(features.data)
    ):
        raise ValueError("Feature matrix contains NaN or infinity.")

    adjacency = _binary_csr(
        adjacency,
        symmetrize=symmetrize,
        remove_self_loops=remove_self_loops,
        name="dataset adjacency",
    )
    node_ids = (
        _largest_component_nodes(adjacency)
        if largest_component
        else np.arange(adjacency.shape[0], dtype=np.int64)
    )
    if node_ids.size != adjacency.shape[0]:
        adjacency = adjacency[node_ids][:, node_ids].tocsr()
        labels = labels[node_ids]
        if features is not None:
            features = features[node_ids].tocsr()
    elif features is not None:
        features = features.tocsr()

    if largest_component and adjacency.shape[0] and np.any(
        np.asarray(adjacency.sum(axis=1)).reshape(-1) == 0
    ):
        raise ValueError("Largest connected component unexpectedly contains an isolate.")

    adjacency = _validate_binary_adjacency(
        adjacency,
        name="processed dataset adjacency",
        require_symmetric=symmetrize,
        allow_self_loops=not remove_self_loops,
    )
    metadata.update(
        {
            "raw_num_nodes": int(raw_shape[0]),
            "largest_component": bool(largest_component),
            "symmetrized": bool(symmetrize),
            "self_loops_removed": bool(remove_self_loops),
        }
    )
    source_hash = file_sha256(source)
    fingerprint = _graph_fingerprint(adjacency, features, labels, node_ids)
    return GraphData(
        adjacency=adjacency,
        features=features,
        labels=labels,
        node_ids=node_ids,
        source_path=str(source),
        source_sha256=source_hash,
        fingerprint=fingerprint,
        metadata=metadata,
    )


def load_attack_npz(
    path: PathLike,
    *,
    expected_shape: Optional[Tuple[int, int]] = None,
    node_ids: Optional[Sequence[int]] = None,
    require_symmetric: bool = True,
    allow_self_loops: bool = False,
) -> sp.csr_matrix:
    """Load a SciPy sparse attacked-adjacency NPZ and validate it.

    If the stored matrix is in the pre-LCC node space, pass the dataset's
    ``node_ids`` together with ``expected_shape``; the same LCC is then applied.
    No silent symmetrization or binarization is performed, because either would
    hide a malformed attack artifact.
    """

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        adjacency = sp.load_npz(str(source)).tocsr()
    except Exception as exc:
        raise ValueError(f"Could not load SciPy sparse attack NPZ {source}: {exc}") from exc

    if expected_shape is not None and tuple(adjacency.shape) != tuple(expected_shape):
        if node_ids is None:
            raise ValueError(
                f"Attacked adjacency has shape {adjacency.shape}; expected {expected_shape}."
            )
        selected = np.asarray(node_ids, dtype=np.int64).reshape(-1)
        if selected.size != expected_shape[0]:
            raise ValueError(
                "node_ids length does not match the expected processed graph size."
            )
        if selected.size and (selected.min() < 0 or selected.max() >= adjacency.shape[0]):
            raise ValueError("node_ids are outside the attacked adjacency node space.")
        adjacency = adjacency[selected][:, selected].tocsr()

    return _validate_binary_adjacency(
        adjacency,
        name="attacked adjacency",
        expected_shape=expected_shape,
        require_symmetric=require_symmetric,
        allow_self_loops=allow_self_loops,
    )


def _class_count_dict(labels: np.ndarray, indices: np.ndarray) -> Dict[str, int]:
    selected = labels[indices]
    values, counts = np.unique(selected, return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def _validate_split_indices(
    split: SplitIndices,
    labels: np.ndarray,
    *,
    require_all_classes: bool = True,
) -> None:
    arrays = {
        "train": np.asarray(split.train, dtype=np.int64).reshape(-1),
        "valid": np.asarray(split.valid, dtype=np.int64).reshape(-1),
        "test": np.asarray(split.test, dtype=np.int64).reshape(-1),
    }
    num_nodes = labels.size
    for name, indices in arrays.items():
        if indices.size and (indices.min() < 0 or indices.max() >= num_nodes):
            raise ValueError(f"Manifest {name} indices are outside [0, {num_nodes}).")
        if np.unique(indices).size != indices.size:
            raise ValueError(f"Manifest {name} split contains duplicate indices.")
    concatenated = np.concatenate(list(arrays.values()))
    if concatenated.size != num_nodes or np.unique(concatenated).size != num_nodes:
        raise ValueError("Split manifest must cover every node exactly once.")
    if require_all_classes:
        expected = set(np.unique(labels).tolist())
        for name, indices in arrays.items():
            observed = set(np.unique(labels[indices]).tolist())
            if observed != expected:
                missing = sorted(expected.difference(observed))
                raise ValueError(f"Manifest {name} split is missing classes {missing}.")


def _split_from_manifest(
    payload: Dict[str, Any],
    path: Path,
    labels: np.ndarray,
    seed: int,
    ratios: Tuple[float, float, float],
    graph_fingerprint: Optional[str],
) -> SplitIndices:
    if int(payload.get("version", -1)) != SPLIT_MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported split manifest version {payload.get('version')} in {path}."
        )
    if int(payload.get("num_nodes", -1)) != labels.size:
        raise ValueError(f"Split manifest {path} belongs to a different node set.")
    if int(payload.get("seed", -1)) != int(seed):
        raise ValueError(
            f"Split manifest seed is {payload.get('seed')}, requested seed is {seed}."
        )
    stored_ratios = tuple(float(x) for x in payload.get("ratios", []))
    if len(stored_ratios) != 3 or not np.allclose(stored_ratios, ratios, atol=1e-12):
        raise ValueError(
            f"Split manifest ratios are {stored_ratios}, requested ratios are {ratios}."
        )
    label_hash = labels_sha256(labels)
    if payload.get("labels_sha256") != label_hash:
        raise ValueError(f"Split manifest {path} has a different labels fingerprint.")
    stored_graph_hash = payload.get("graph_fingerprint")
    if graph_fingerprint is not None and stored_graph_hash != graph_fingerprint:
        raise ValueError(f"Split manifest {path} belongs to a different graph.")

    split = SplitIndices(
        train=np.asarray(payload["indices"]["train"], dtype=np.int64),
        valid=np.asarray(payload["indices"]["valid"], dtype=np.int64),
        test=np.asarray(payload["indices"]["test"], dtype=np.int64),
        seed=int(seed),
        ratios=ratios,
        manifest_path=str(path),
        labels_sha256=label_hash,
    )
    _validate_split_indices(split, labels)
    return split


def get_or_create_stratified_split(
    labels: np.ndarray,
    manifest_path: PathLike,
    *,
    seed: int,
    train_ratio: float = 0.10,
    valid_ratio: float = 0.10,
    test_ratio: float = 0.80,
    graph_fingerprint: Optional[str] = None,
    dataset_id: Optional[str] = None,
    overwrite: bool = False,
) -> SplitIndices:
    """Create once, then strictly reuse, a stratified 10/10/80 split.

    An existing manifest is never silently regenerated.  Its seed, ratios,
    labels hash, graph fingerprint, coverage, disjointness, and class coverage
    are checked before use.
    """

    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    ratios = (float(train_ratio), float(valid_ratio), float(test_ratio))
    if any(value <= 0.0 or value >= 1.0 for value in ratios):
        raise ValueError(f"Split ratios must lie in (0, 1); got {ratios}.")
    if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Split ratios must sum to one; got {ratios}.")
    path = Path(manifest_path).expanduser().resolve()

    if path.exists() and not overwrite:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return _split_from_manifest(
            payload, path, labels, int(seed), ratios, graph_fingerprint
        )

    try:
        from sklearn.model_selection import train_test_split
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise ImportError("scikit-learn is required to create stratified splits.") from exc

    indices = np.arange(labels.size, dtype=np.int64)
    train_valid_ratio = train_ratio + valid_ratio
    try:
        train_valid, test = train_test_split(
            indices,
            train_size=train_valid_ratio,
            test_size=test_ratio,
            stratify=labels,
            random_state=int(seed),
        )
        train, valid = train_test_split(
            train_valid,
            train_size=train_ratio / train_valid_ratio,
            test_size=valid_ratio / train_valid_ratio,
            stratify=labels[train_valid],
            random_state=int(seed) + 1,
        )
    except ValueError as exc:
        raise ValueError(
            "Could not create a stratified split; every class needs enough nodes "
            "to appear in train, validation, and test."
        ) from exc

    label_hash = labels_sha256(labels)
    split = SplitIndices(
        train=np.sort(np.asarray(train, dtype=np.int64)),
        valid=np.sort(np.asarray(valid, dtype=np.int64)),
        test=np.sort(np.asarray(test, dtype=np.int64)),
        seed=int(seed),
        ratios=ratios,
        manifest_path=str(path),
        labels_sha256=label_hash,
    )
    _validate_split_indices(split, labels)

    payload: Dict[str, Any] = {
        "version": SPLIT_MANIFEST_VERSION,
        "dataset_id": dataset_id,
        "num_nodes": int(labels.size),
        "seed": int(seed),
        "ratios": list(ratios),
        "labels_sha256": label_hash,
        "graph_fingerprint": graph_fingerprint,
        "sizes": {
            "train": int(split.train.size),
            "valid": int(split.valid.size),
            "test": int(split.test.size),
        },
        "class_counts": {
            "all": _class_count_dict(labels, indices),
            "train": _class_count_dict(labels, split.train),
            "valid": _class_count_dict(labels, split.valid),
            "test": _class_count_dict(labels, split.test),
        },
        "indices": {
            "train": split.train.tolist(),
            "valid": split.valid.tolist(),
            "test": split.test.tolist(),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return split


# A readable alias for callers that think in terms of manifests.
load_or_create_split_manifest = get_or_create_stratified_split


def validate_attack(
    clean_adjacency: sp.spmatrix,
    attacked_adjacency: sp.spmatrix,
    *,
    requested_rate: Optional[float] = None,
    requested_budget: Optional[int] = None,
    budget_tolerance: int = 0,
    strict_budget: bool = True,
) -> AttackAudit:
    """Validate an undirected structural attack and count canonical flips.

    The rate convention matches WGTL's attack generator:
    ``budget = int(rate * number_of_clean_undirected_edges)``.
    """

    if int(budget_tolerance) != budget_tolerance or int(budget_tolerance) < 0:
        raise ValueError("budget_tolerance must be a non-negative integer.")

    clean = _validate_binary_adjacency(
        clean_adjacency,
        name="clean adjacency",
        require_symmetric=True,
        allow_self_loops=False,
    )
    attacked = _validate_binary_adjacency(
        attacked_adjacency,
        name="attacked adjacency",
        expected_shape=clean.shape,
        require_symmetric=True,
        allow_self_loops=False,
    )
    clean_upper = sp.triu(clean, k=1, format="csr")
    attacked_upper = sp.triu(attacked, k=1, format="csr")
    intersection = clean_upper.multiply(attacked_upper)
    retained = int(intersection.nnz)
    clean_edges = int(clean_upper.nnz)
    attacked_edges = int(attacked_upper.nnz)
    additions = attacked_edges - retained
    deletions = clean_edges - retained
    flips = additions + deletions

    if requested_budget is not None:
        if int(requested_budget) != requested_budget or int(requested_budget) < 0:
            raise ValueError("requested_budget must be a non-negative integer.")
    if requested_rate is not None:
        if not np.isfinite(requested_rate) or requested_rate < 0:
            raise ValueError("requested_rate must be finite and non-negative.")
        rate_budget = int(float(requested_rate) * clean_edges)
        if requested_budget is not None and int(requested_budget) != rate_budget:
            raise ValueError(
                f"requested_budget={requested_budget} conflicts with rate-derived "
                f"budget={rate_budget}."
            )
        requested_budget = rate_budget
    budget_error = (
        None if requested_budget is None else flips - int(requested_budget)
    )
    if (
        strict_budget
        and budget_error is not None
        and abs(budget_error) > int(budget_tolerance)
    ):
        raise ValueError(
            f"Attack flip budget mismatch: observed {flips}, expected "
            f"{requested_budget} (error {budget_error})."
        )

    return AttackAudit(
        clean_edges=clean_edges,
        attacked_edges=attacked_edges,
        additions=additions,
        deletions=deletions,
        flips=flips,
        actual_rate=(float(flips) / clean_edges if clean_edges else 0.0),
        requested_rate=(None if requested_rate is None else float(requested_rate)),
        requested_budget=(
            None if requested_budget is None else int(requested_budget)
        ),
        budget_error=budget_error,
        clean_sha256=sparse_sha256(clean),
        attacked_sha256=sparse_sha256(attacked),
    )


def load_wgtl_protocol(
    dataset_path: PathLike,
    split_manifest_path: PathLike,
    *,
    seed: int,
    attack_path: Optional[PathLike] = None,
    attack_rate: Optional[float] = None,
    attack_budget: Optional[int] = None,
    largest_component: bool = True,
    overwrite_split: bool = False,
) -> ProtocolData:
    """Load a WGTL-format dataset, fixed split, and optional attacked graph."""

    graph = load_deeprobust_npz(
        dataset_path,
        symmetrize=True,
        largest_component=largest_component,
        remove_self_loops=True,
    )
    split = get_or_create_stratified_split(
        graph.labels,
        split_manifest_path,
        seed=seed,
        graph_fingerprint=graph.fingerprint,
        dataset_id=Path(dataset_path).stem,
        overwrite=overwrite_split,
    )
    if attack_path is None:
        attacked = graph.adjacency.copy()
        requested_rate = 0.0 if attack_rate is None else attack_rate
        audit = validate_attack(
            graph.adjacency,
            attacked,
            requested_rate=requested_rate,
            requested_budget=attack_budget,
        )
        resolved_attack_path = None
    else:
        attacked = load_attack_npz(
            attack_path,
            expected_shape=graph.adjacency.shape,
            node_ids=graph.node_ids,
            require_symmetric=True,
            allow_self_loops=False,
        )
        audit = validate_attack(
            graph.adjacency,
            attacked,
            requested_rate=attack_rate,
            requested_budget=attack_budget,
        )
        resolved_attack_path = str(Path(attack_path).expanduser().resolve())
    return ProtocolData(
        graph=graph,
        split=split,
        attacked_adjacency=attacked,
        attack=audit,
        attack_path=resolved_attack_path,
    )


__all__ = [
    "AttackAudit",
    "GraphData",
    "ProtocolData",
    "SplitIndices",
    "file_sha256",
    "get_or_create_stratified_split",
    "labels_sha256",
    "load_attack_npz",
    "load_deeprobust_npz",
    "load_or_create_split_manifest",
    "load_wgtl_protocol",
    "sparse_sha256",
    "validate_attack",
]
