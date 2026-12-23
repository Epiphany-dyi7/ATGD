"""Run fixed-split, same-backbone-family MetaAttack comparisons on snap-patents.

The default phase is ``validation`` and does not use test labels for training,
checkpoint selection, or reported metrics.  Choose hyperparameters from
validation JSON files, then rerun the frozen configuration with ``--phase
test`` for the final comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from .baselines import FilterBankClassifier
from .data import ProtocolData, file_sha256, load_wgtl_protocol
from .metrics import (
    edge_detection_metrics,
    edge_retention_metrics,
    make_edge_labels,
    node_classification_metrics,
)
from .model import (
    ATGDHet,
    ATGDHetConfig,
    DenseAdjacencyConfig,
    HeterophilyFilterBank,
    HeterophilyFilterConfig,
    TSMConfig,
)
from .topology import (
    compute_topology_features,
    pair_topology_features,
    sample_synthetic_non_edges,
)
from .training import (
    ATGDTrainConfig,
    TrainConfig,
    fit_atgd,
    fit_classifier,
    set_seed,
)
from .wgtl import WGTLComparator, WGTLConfig, pool_persistence_images


SCHEMA = "atgd-het.meta-comparison.v1"


def _parse_rates(value: str) -> Tuple[float, ...]:
    try:
        rates = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("rates must be comma-separated floats") from exc
    if not rates or any(rate < 0 or rate > 1 for rate in rates):
        raise argparse.ArgumentTypeError("rates must lie in [0, 1]")
    return rates


def _parse_seeds(value: str) -> Tuple[int, ...]:
    try:
        seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def _parse_methods(value: str) -> Tuple[str, ...]:
    methods = tuple(item.strip().lower() for item in value.split(",") if item.strip())
    allowed = {"base", "wgtl", "atgd"}
    unknown = set(methods).difference(allowed)
    if not methods or unknown:
        raise argparse.ArgumentTypeError(
            "methods must be drawn from base,wgtl,atgd; unknown=" + str(sorted(unknown))
        )
    return methods


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_safe_json(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _safe_json(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return _safe_json(value.detach().cpu().item())
        return _safe_json(value.detach().cpu().tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _module_sha256(module: torch.nn.Module) -> str:
    """Fingerprint an initialized module so backbone parity is auditable."""

    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _backbone_audit(
    config: HeterophilyFilterConfig,
    backbones: Sequence[HeterophilyFilterBank],
) -> Dict[str, Any]:
    hashes = [_module_sha256(backbone) for backbone in backbones]
    return {
        "architecture": "HeterophilyFilterBank",
        "comparison_scope": "same_architecture_and_hyperparameters",
        "config": asdict(config),
        "instances": len(backbones),
        "parameters_per_instance": [
            int(sum(parameter.numel() for parameter in backbone.parameters()))
            for backbone in backbones
        ],
        "initial_state_sha256": hashes,
        "initial_states_identical_within_method": len(set(hashes)) <= 1,
    }


def _rate_token(rate: float) -> str:
    return "0.0" if rate == 0 else f"{rate:g}"


def _attack_path(data_dir: Path, rate: float) -> Optional[Path]:
    if rate == 0:
        return None
    return data_dir / f"snap-patents_meta_adj_{_rate_token(rate)}.npz"


def _load_protocol(args: argparse.Namespace, rate: float, seed: int) -> ProtocolData:
    split = Path(args.output_dir) / "splits" / f"snap-patents_seed{seed}.json"
    return load_wgtl_protocol(
        Path(args.data_dir) / "snap-patents.npz",
        split,
        seed=seed,
        attack_path=_attack_path(Path(args.data_dir), rate),
        attack_rate=rate,
    )


def _torch_inputs(protocol: ProtocolData):
    if protocol.graph.features is None:
        raise ValueError("snap-patents is expected to have node features")
    x = torch.from_numpy(protocol.graph.features.toarray()).float()
    y = torch.from_numpy(protocol.graph.labels).long()
    train = torch.from_numpy(protocol.split.train).long()
    valid = torch.from_numpy(protocol.split.valid).long()
    test = torch.from_numpy(protocol.split.test).long()
    topology = compute_topology_features(protocol.attacked_adjacency)
    edge_index = torch.from_numpy(topology.edge_index).long()
    edge_attr = torch.from_numpy(topology.edge_attr).float()
    edge_weight = torch.ones(edge_index.shape[1], dtype=x.dtype)
    return x, y, train, valid, test, topology, edge_index, edge_attr, edge_weight


def _initial_dense(protocol: ProtocolData, edge_index: torch.Tensor) -> torch.Tensor:
    dense = torch.zeros(
        (protocol.graph.num_nodes, protocol.graph.num_nodes), dtype=torch.float32
    )
    if edge_index.numel():
        u, v = edge_index
        dense[u, v] = 1.0
        dense[v, u] = 1.0
    return dense


def _persistence_paths(
    data_dir: Path, rate: float, source: str
) -> Tuple[Path, Path]:
    if source == "clean" or rate == 0:
        token = "0.0"
        return (
            data_dir / f"snap-patents_{token}_localPI.npz",
            data_dir / f"snap-patents_{token}_PI.npz",
        )
    token = _rate_token(rate)
    return (
        data_dir / f"snap-patents_{token}_localPInew.npz",
        data_dir / f"snap-patents_{token}_PInew.npz",
    )


def _load_wgtl_features(
    protocol: ProtocolData,
    data_dir: Path,
    rate: float,
    source: str,
    pool_size: int,
    allow_degenerate: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    local_path, global_path = _persistence_paths(data_dir, rate, source)
    if not local_path.is_file() or not global_path.is_file():
        raise FileNotFoundError(
            f"Missing persistence images: {local_path} or {global_path}"
        )
    with np.load(str(local_path), allow_pickle=False) as local_archive:
        if "arr_0" not in local_archive.files:
            raise ValueError(f"Local PI archive has no arr_0: {local_path}")
        local_raw = local_archive["arr_0"]
    with np.load(str(global_path), allow_pickle=False) as global_archive:
        if "arr_0" not in global_archive.files:
            raise ValueError(f"Global PI archive has no arr_0: {global_path}")
        global_raw = global_archive["arr_0"]
    if local_raw.ndim != 3:
        raise ValueError(
            f"local persistence images must have shape [N,H,W], got {local_raw.shape}"
        )
    if global_raw.ndim not in (2, 3) or (
        global_raw.ndim == 3 and global_raw.shape[0] != 1
    ):
        raise ValueError(
            "global persistence image must have shape [H,W] or [1,H,W]; "
            f"got {global_raw.shape}"
        )
    if not np.all(np.isfinite(local_raw)) or not np.all(np.isfinite(global_raw)):
        raise ValueError("Persistence images contain NaN or infinity")
    if local_raw.shape[0] != protocol.graph.num_nodes:
        raw_nodes = protocol.graph.metadata.get("raw_num_nodes")
        if local_raw.shape[0] == raw_nodes:
            local_raw = local_raw[protocol.graph.node_ids]
        else:
            raise ValueError("local persistence images do not align with graph nodes")
    local_range = float(np.ptp(local_raw))
    global_range = float(np.ptp(global_raw))
    local_is_degenerate = local_range <= 1e-12
    global_is_degenerate = global_range <= 1e-12
    if local_is_degenerate and not allow_degenerate:
        raise ValueError(
            f"Degenerate local persistence images in {local_path}: every cell "
            "has effectively the same value. Regenerate the poisoned PI artifact "
            "or pass --allow-degenerate-pi only for a diagnostic smoke run."
        )

    local = pool_persistence_images(torch.from_numpy(local_raw).float(), pool_size)
    global_feature = pool_persistence_images(
        torch.from_numpy(global_raw).float(), pool_size
    ).reshape(1, -1)

    # Feature scaling uses the training nodes only. It reads no validation/test
    # labels and prevents a few high-mass PI cells from dominating attention.
    train = torch.from_numpy(protocol.split.train).long()
    mean = local[train].mean(dim=0, keepdim=True)
    scale = local[train].std(dim=0, keepdim=True).clamp_min(1e-6)
    local = (local - mean) / scale
    global_feature = (global_feature - mean) / scale
    node_variance = local_raw.reshape(local_raw.shape[0], -1).var(axis=1)
    resolved_source = "clean" if source == "clean" or rate == 0 else "poisoned"
    audit = {
        "requested_source": source,
        "resolved_source": resolved_source,
        "rate": float(rate),
        "local_path": str(local_path.resolve()),
        "global_path": str(global_path.resolve()),
        "local_sha256": file_sha256(local_path),
        "global_sha256": file_sha256(global_path),
        "local_raw_std": float(local_raw.std()),
        "global_raw_std": float(global_raw.std()),
        "local_value_range": local_range,
        "global_value_range": global_range,
        "local_is_degenerate": local_is_degenerate,
        "global_is_degenerate": global_is_degenerate,
        "local_channel_has_variation": not local_is_degenerate,
        "global_channel_has_variation": not global_is_degenerate,
        # Clean topology at a non-zero attack rate is useful only as an oracle
        # upper bound; it is unavailable to a defense receiving a poisoned graph.
        "uses_clean_topology_oracle": bool(
            rate > 0 and resolved_source == "clean"
        ),
        "degenerate_override": bool(allow_degenerate),
        "varying_local_nodes": int(np.count_nonzero(node_variance > 1e-12)),
        "pooled_dim": int(local.shape[1]),
    }
    return local, global_feature, audit


def _common_filter_config(args: argparse.Namespace) -> HeterophilyFilterConfig:
    return HeterophilyFilterConfig(
        dropout=args.dropout,
        relation_strength=args.relation_strength,
        self_loop_weight=1.0,
        use_layer_norm=True,
    )


def _train_config(args: argparse.Namespace, seed: int) -> TrainConfig:
    return TrainConfig(
        epochs=args.epochs,
        patience=args.patience,
        min_epochs=args.min_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=seed,
    )


def _atgd_train_config(args: argparse.Namespace, seed: int) -> ATGDTrainConfig:
    return ATGDTrainConfig(
        epochs=args.epochs,
        patience=args.patience,
        min_epochs=args.min_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=seed,
        lr_adjacency=args.lr_adjacency,
        inner_steps=args.inner_steps,
        outer_steps=args.outer_steps,
        adjacency_warmup_epochs=args.adjacency_warmup,
        adjacency_classification_weight=args.adjacency_classification_weight,
        branch_classification_weight=args.branch_classification_weight,
        authenticity_weight=args.authenticity_weight,
        relation_weight=args.relation_weight,
        gate_prior_weight=args.gate_prior_weight,
        fusion_prior_weight=args.fusion_prior_weight,
        positive_trust_target=args.positive_trust_target,
        authenticity_consistency_weight=args.authenticity_consistency_weight,
        authenticity_warmup_epochs=args.authenticity_warmup,
        authenticity_trim_margin=args.authenticity_trim_margin,
        minimum_trusted_fraction=args.minimum_trusted_fraction,
        pseudo_relation_confidence=args.pseudo_relation_confidence,
        svt_every=args.svt_every,
    )


def _evaluate_output(
    log_probs: torch.Tensor,
    labels: torch.Tensor,
    index: torch.Tensor,
) -> Dict[str, Any]:
    return node_classification_metrics(
        labels[index], log_probs[index]
    ).to_dict()


def _purified_adjacency(
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
) -> sp.csr_matrix:
    pairs = edge_index.detach().cpu().numpy()
    values = edge_weight.detach().cpu().numpy().astype(np.float32, copy=False)
    rows = np.concatenate((pairs[0], pairs[1]))
    cols = np.concatenate((pairs[1], pairs[0]))
    weights = np.concatenate((values, values))
    return sp.csr_matrix((weights, (rows, cols)), shape=(num_nodes, num_nodes))


def execute_one(
    args: argparse.Namespace, method: str, rate: float, seed: int
) -> Dict[str, Any]:
    set_seed(seed)
    protocol = _load_protocol(args, rate, seed)
    (
        x,
        labels,
        train_index,
        valid_index,
        test_index,
        topology,
        edge_index,
        edge_attr,
        edge_weight,
    ) = _torch_inputs(protocol)
    evaluation_index = valid_index if args.phase == "validation" else test_index
    filter_config = _common_filter_config(args)
    topology_audit: Optional[Dict[str, Any]] = None
    edge_metrics: Optional[Dict[str, Any]] = None
    branch_node_metrics: Optional[Dict[str, Any]] = None
    backbone_audit: Dict[str, Any]

    if method == "base":
        backbone = HeterophilyFilterBank(
            x.shape[1], args.hidden, filter_config
        )
        model = FilterBankClassifier(
            backbone, args.hidden, protocol.graph.num_classes, args.dropout
        )
        backbone_audit = _backbone_audit(filter_config, (backbone,))
        result = fit_classifier(
            model,
            lambda: model(x, edge_index, edge_weight),
            labels,
            train_index,
            valid_index,
            _train_config(args, seed),
            method="filter-bank",
        )
        model.eval()
        with torch.no_grad():
            output = model(x, edge_index, edge_weight)
    elif method == "wgtl":
        local_topology, global_topology, topology_audit = _load_wgtl_features(
            protocol,
            Path(args.data_dir),
            rate,
            args.wgtl_topology_source,
            args.pi_pool_size,
            args.allow_degenerate_pi,
        )
        backbone = HeterophilyFilterBank(
            x.shape[1], args.hidden, filter_config
        )
        wgtl_config = WGTLConfig(
            hidden_channels=args.hidden,
            out_channels=protocol.graph.num_classes,
            local_topology_dim=local_topology.shape[1],
            global_topology_dim=global_topology.shape[1],
            dropout=args.dropout,
            topology_loss_weight=args.topology_loss_weight,
        )
        model = WGTLComparator(backbone, wgtl_config)
        backbone_audit = _backbone_audit(filter_config, (backbone,))
        forward = lambda: model(
            x, edge_index, edge_weight, local_topology, global_topology
        )
        result = fit_classifier(
            model,
            forward,
            labels,
            train_index,
            valid_index,
            _train_config(args, seed),
            method="wgtl-same-backbone",
            auxiliary_loss_weight=wgtl_config.topology_loss_weight,
        )
        model.eval()
        with torch.no_grad():
            output = forward()
    else:
        negative_count = max(
            1, int(round(edge_index.shape[1] * args.synthetic_negative_ratio))
        )
        negative_np = sample_synthetic_non_edges(
            protocol.attacked_adjacency,
            negative_count,
            seed=seed + 104729,
            degree_matched_fraction=args.degree_matched_fraction,
            pagerank=topology.pagerank,
        )
        negative_raw, _, _ = pair_topology_features(
            protocol.attacked_adjacency,
            negative_np,
            pagerank=topology.pagerank,
        )
        negative_attr = torch.from_numpy(
            topology.stats.transform(negative_raw)
        ).float()
        negative_edge_index = torch.from_numpy(negative_np).long()
        adjacency_config = DenseAdjacencyConfig(
            l1_weight=args.l1_weight,
            nuclear_weight=args.nuclear_weight,
            degree_retention_weight=args.degree_retention_weight,
            reconstruction_weight=args.reconstruction_weight,
            suspicious_removal_weight=args.suspicious_removal_weight,
            svt_rank=args.svt_rank,
            svt_oversampling=args.svt_oversampling,
            svt_power_iterations=args.svt_power_iterations,
            svt_seed=seed,
        )
        tsm_config = TSMConfig(
            node_channels=args.tsm_node_channels,
            edge_channels=args.tsm_edge_channels,
            dropout=args.tsm_dropout,
            trust_prior=args.trust_prior,
            relation_prior=args.relation_prior,
            gate_threshold=args.gate_threshold,
            gate_temperature=args.gate_temperature,
        )
        model_config = ATGDHetConfig(
            in_channels=x.shape[1],
            hidden_channels=args.hidden,
            out_channels=protocol.graph.num_classes,
            topology_dim=edge_attr.shape[1],
            tsm=tsm_config,
            filter_bank=filter_config,
            adjacency=adjacency_config,
        )
        model = ATGDHet(_initial_dense(protocol, edge_index), model_config)
        # Original ATGD has two graph channels.  Both use the same backbone
        # architecture/config as the controls, but they are separate learned
        # instances; record that distinction instead of claiming weight sharing.
        backbone_audit = _backbone_audit(
            filter_config,
            (model.clean_filter_bank, model.original_filter_bank),
        )
        result = fit_atgd(
            model,
            x,
            edge_index,
            edge_attr,
            labels,
            train_index,
            valid_index,
            negative_edge_index,
            negative_attr,
            _atgd_train_config(args, seed),
            attack_rate=rate,
        )
        model.eval()
        with torch.no_grad():
            output = model(x, edge_index, edge_attr)
        attack_labels = make_edge_labels(
            protocol.graph.adjacency,
            protocol.attacked_adjacency,
            candidates="attacked",
        )
        if not np.array_equal(attack_labels.edge_index, topology.edge_index):
            raise RuntimeError("edge metric order does not match TSM edge order")
        detection = edge_detection_metrics(
            output.edge_scores.trust_probability,
            attack_labels,
            higher_is_attack=False,
            # Deleted edges are absent from the attacked-edge candidate set and
            # cannot be ranked by an edge trust scorer.  Precision@budget must
            # therefore use the number of attack additions, not all flips.
            budget=protocol.attack.additions,
        )
        purified = _purified_adjacency(
            protocol.graph.num_nodes, edge_index, output.clean_edge_weight
        )
        # Same/cross-label retention inspects labels at every endpoint.  Keep it
        # out of validation artifacts so hyperparameter selection cannot see a
        # statistic derived from held-out test labels.
        retention = None
        if args.phase == "test":
            retention = edge_retention_metrics(
                protocol.graph.adjacency,
                protocol.attacked_adjacency,
                purified,
                protocol.graph.labels,
                purified_edge_threshold=args.purification_threshold,
            )
        edge_metrics = {
            "detection": detection.to_dict(),
            "retention": retention.to_dict() if retention is not None else None,
            "retention_label_scope": (
                "all_nodes_final_test_only" if retention is not None else "withheld"
            ),
            "mean_soft_gate": float(output.edge_scores.soft_gate.mean().item()),
            "mean_trust": float(
                output.edge_scores.trust_probability.mean().item()
            ),
            "mean_relation": float(
                output.edge_scores.relation_probability.mean().item()
            ),
            "mean_fusion_alpha": float(output.fusion_alpha.mean().item()),
            "embedding_fusion_path_weight": float(
                output.fusion_path_weight.item()
            ),
        }
        branch_node_metrics = {
            "purified_channel": _evaluate_output(
                torch.log_softmax(output.clean_logits, dim=1),
                labels,
                evaluation_index,
            ),
            "original_channel": _evaluate_output(
                torch.log_softmax(output.original_logits, dim=1),
                labels,
                evaluation_index,
            ),
        }

    node_metrics = _evaluate_output(
        output.log_probs, labels, evaluation_index
    )
    payload: Dict[str, Any] = {
        "schema": SCHEMA,
        "method": method,
        "phase": args.phase,
        "rate": rate,
        "seed": seed,
        "node_metrics": node_metrics,
        "training": result.to_dict(),
        "attack": protocol.attack.to_dict(),
        "split_manifest": protocol.split.manifest_path,
        "split_sizes": {
            "train": int(train_index.numel()),
            "valid": int(valid_index.numel()),
            "test": int(test_index.numel()),
        },
        "graph": {
            "nodes": protocol.graph.num_nodes,
            "edges": protocol.graph.num_edges,
            "features": protocol.graph.num_features,
            "classes": protocol.graph.num_classes,
            "fingerprint": protocol.graph.fingerprint,
        },
        "topology_audit": topology_audit,
        "backbone_audit": backbone_audit,
        "edge_metrics": edge_metrics,
        "branch_node_metrics": branch_node_metrics,
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "config": vars(args),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            # ru_maxrss is cumulative for the whole process, so it is not a
            # per-method peak when several methods run in one invocation.
            "process_cumulative_max_rss": int(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            ),
        },
    }
    return _safe_json(payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", default="WGTL/data/snap-patents", help="WGTL data directory"
    )
    parser.add_argument(
        "--output-dir", default="atgd_het/results", help="result directory"
    )
    parser.add_argument("--methods", type=_parse_methods, default=("base", "wgtl", "atgd"))
    parser.add_argument("--rates", type=_parse_rates, default=(0.05,))
    parser.add_argument("--seeds", type=_parse_seeds, default=(15,))
    parser.add_argument("--phase", choices=("validation", "test"), default="validation")
    parser.add_argument("--tag", default="default")
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--relation-strength", type=float, default=1.0)

    parser.add_argument("--wgtl-topology-source", choices=("poisoned", "clean"), default="poisoned")
    parser.add_argument("--pi-pool-size", type=int, default=10)
    parser.add_argument("--topology-loss-weight", type=float, default=1e-3)
    parser.add_argument(
        "--allow-degenerate-pi",
        action="store_true",
        help="allow constant PI artifacts for diagnostic smoke runs only",
    )

    parser.add_argument("--lr-adjacency", type=float, default=2e-2)
    parser.add_argument("--inner-steps", type=int, default=1)
    parser.add_argument("--outer-steps", type=int, default=1)
    parser.add_argument("--adjacency-warmup", type=int, default=10)
    parser.add_argument("--adjacency-classification-weight", type=float, default=1.0)
    parser.add_argument("--branch-classification-weight", type=float, default=0.25)
    parser.add_argument("--authenticity-weight", type=float, default=0.25)
    parser.add_argument("--relation-weight", type=float, default=0.20)
    parser.add_argument("--gate-prior-weight", type=float, default=0.10)
    parser.add_argument("--fusion-prior-weight", type=float, default=0.01)
    parser.add_argument("--positive-trust-target", type=float, default=0.90)
    parser.add_argument("--authenticity-consistency-weight", type=float, default=0.25)
    parser.add_argument("--authenticity-warmup", type=int, default=5)
    parser.add_argument("--authenticity-trim-margin", type=float, default=0.05)
    parser.add_argument("--minimum-trusted-fraction", type=float, default=0.50)
    parser.add_argument("--pseudo-relation-confidence", type=float, default=0.75)
    parser.add_argument("--synthetic-negative-ratio", type=float, default=0.50)
    parser.add_argument(
        "--role-matched-fraction",
        "--degree-matched-fraction",
        dest="degree_matched_fraction",
        type=float,
        default=1.0,
        help="fraction of synthetic nonedges matched to observed endpoint degree/PageRank roles",
    )
    parser.add_argument("--trust-prior", type=float, default=0.90)
    parser.add_argument("--relation-prior", type=float, default=0.15)
    parser.add_argument("--gate-threshold", type=float, default=0.50)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--tsm-node-channels", type=int, default=32)
    parser.add_argument("--tsm-edge-channels", type=int, default=64)
    parser.add_argument("--tsm-dropout", type=float, default=0.20)
    parser.add_argument("--l1-weight", type=float, default=5e-4)
    parser.add_argument("--nuclear-weight", type=float, default=0.01)
    parser.add_argument("--degree-retention-weight", type=float, default=0.10)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--suspicious-removal-weight", type=float, default=0.10)
    parser.add_argument("--svt-rank", type=int, default=16)
    parser.add_argument("--svt-oversampling", type=int, default=4)
    parser.add_argument("--svt-power-iterations", type=int, default=0)
    parser.add_argument("--svt-every", type=int, default=20)
    parser.add_argument("--purification-threshold", type=float, default=0.5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    for rate in args.rates:
        for seed in args.seeds:
            for method in args.methods:
                name = (
                    f"{args.phase}_{method}_meta_r{_rate_token(rate)}_"
                    f"s{seed}_{args.tag}.json"
                )
                output_path = Path(args.output_dir) / args.phase / name
                if output_path.exists() and not args.overwrite:
                    print(f"skip existing {output_path}")
                    continue
                payload = execute_one(args, method, rate, seed)
                _atomic_json(output_path, payload)
                metrics = payload["node_metrics"]
                print(
                    f"{method} rate={rate:g} seed={seed} {args.phase} "
                    f"accuracy={metrics['accuracy']:.6f} -> {output_path}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
