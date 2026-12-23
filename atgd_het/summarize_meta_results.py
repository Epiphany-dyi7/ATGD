"""Aggregate and audit paired ATGD/WGTL-SB MetaAttack result JSON files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy import stats


SCHEMA = "atgd-het.paired-summary.v1"


def _parse_seeds(value: str) -> List[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def _rate_token(rate: float) -> str:
    return "0.0" if rate == 0 else f"{rate:g}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"result is not a JSON object: {path}")
    return value


def _atomic_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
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
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _summary(values: Iterable[float]) -> Dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot summarize an empty sequence")
    return {
        "mean": float(array.mean()),
        "std_sample": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "count": int(array.size),
    }


def _nested(result: Dict[str, Any], *keys: str) -> Any:
    value: Any = result
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise ValueError("missing result field: " + ".".join(keys))
        value = value[key]
    return value


def aggregate(
    result_dir: Path,
    *,
    rate: float,
    seeds: Sequence[int],
    tag: str,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    graph_fingerprints = set()
    attacked_hashes = set()
    clean_hashes = set()
    common_backbone_configs = set()
    backbone_widths = set()
    result_files: List[Dict[str, str]] = []

    for seed in seeds:
        pair: Dict[str, Dict[str, Any]] = {}
        paths: Dict[str, Path] = {}
        for method in ("atgd", "wgtl"):
            name = (
                f"test_{method}_meta_r{_rate_token(rate)}_s{seed}_{tag}.json"
            )
            path = result_dir / "test" / name
            if not path.is_file():
                raise FileNotFoundError(path)
            result = _load(path)
            if result.get("phase") != "test" or result.get("method") != method:
                raise ValueError(f"phase/method mismatch in {path}")
            if abs(float(result.get("rate")) - rate) > 1e-12:
                raise ValueError(f"attack-rate mismatch in {path}")
            if int(result.get("seed")) != seed:
                raise ValueError(f"seed mismatch in {path}")
            pair[method] = result
            paths[method] = path
            graph_fingerprints.add(_nested(result, "graph", "fingerprint"))
            attacked_hashes.add(_nested(result, "attack", "attacked_sha256"))
            clean_hashes.add(_nested(result, "attack", "clean_sha256"))
            backbone = _nested(result, "backbone_audit")
            common_backbone_configs.add(
                json.dumps(backbone["config"], sort_keys=True)
            )
            backbone_widths.add(int(backbone["parameters_per_instance"][0]))
            result_files.append(
                {"path": str(path), "sha256": _sha256(path)}
            )

        if pair["atgd"]["split_manifest"] != pair["wgtl"]["split_manifest"]:
            raise ValueError(f"methods use different split manifests for seed {seed}")
        for key in (
            "hidden",
            "dropout",
            "lr",
            "weight_decay",
            "epochs",
            "min_epochs",
            "patience",
            "relation_strength",
        ):
            if pair["atgd"]["config"][key] != pair["wgtl"]["config"][key]:
                raise ValueError(f"common config mismatch for seed {seed}: {key}")

        topology = pair["wgtl"].get("topology_audit")
        if not isinstance(topology, dict):
            raise ValueError(f"missing WGTL topology audit for seed {seed}")
        if topology.get("uses_clean_topology_oracle"):
            raise ValueError("clean-topology oracle results cannot enter the main table")
        if topology.get("local_is_degenerate"):
            raise ValueError("degenerate local PI results cannot enter the main table")

        atgd_accuracy = float(_nested(pair["atgd"], "node_metrics", "accuracy"))
        wgtl_accuracy = float(_nested(pair["wgtl"], "node_metrics", "accuracy"))
        rows.append(
            {
                "seed": seed,
                "atgd_accuracy": atgd_accuracy,
                "wgtl_accuracy": wgtl_accuracy,
                "paired_difference": atgd_accuracy - wgtl_accuracy,
                "split_manifest": pair["atgd"]["split_manifest"],
                "atgd_best_validation_accuracy": float(
                    _nested(pair["atgd"], "training", "best_valid_accuracy")
                ),
                "wgtl_best_validation_accuracy": float(
                    _nested(pair["wgtl"], "training", "best_valid_accuracy")
                ),
                "atgd_edge_roc_auc": float(
                    _nested(pair["atgd"], "edge_metrics", "detection", "roc_auc")
                ),
                "atgd_edge_average_precision": float(
                    _nested(
                        pair["atgd"],
                        "edge_metrics",
                        "detection",
                        "average_precision",
                    )
                ),
                "atgd_attack_addition_removal": float(
                    _nested(
                        pair["atgd"],
                        "edge_metrics",
                        "retention",
                        "attack_addition_removal",
                    )
                ),
                "atgd_clean_edge_retention": float(
                    _nested(
                        pair["atgd"],
                        "edge_metrics",
                        "retention",
                        "clean_edge_retention",
                    )
                ),
                "atgd_heterophilous_clean_retention": float(
                    _nested(
                        pair["atgd"],
                        "edge_metrics",
                        "retention",
                        "heterophilous_clean_retention",
                    )
                ),
            }
        )

    if len(graph_fingerprints) != 1 or len(attacked_hashes) != 1 or len(clean_hashes) != 1:
        raise ValueError("paired runs do not share one graph/attack artifact")
    if len(common_backbone_configs) != 1 or len(backbone_widths) != 1:
        raise ValueError("paired runs do not share one backbone configuration")

    atgd = np.asarray([row["atgd_accuracy"] for row in rows])
    wgtl = np.asarray([row["wgtl_accuracy"] for row in rows])
    difference = atgd - wgtl
    if difference.size > 1:
        standard_error = float(difference.std(ddof=1) / np.sqrt(difference.size))
        critical = float(stats.t.ppf(0.975, difference.size - 1))
        confidence_interval = [
            float(difference.mean() - critical * standard_error),
            float(difference.mean() + critical * standard_error),
        ]
        paired_p_value = float(stats.ttest_rel(atgd, wgtl).pvalue)
    else:
        standard_error = 0.0
        confidence_interval = [float(difference[0]), float(difference[0])]
        paired_p_value = 1.0

    edge_keys = (
        "atgd_edge_roc_auc",
        "atgd_edge_average_precision",
        "atgd_attack_addition_removal",
        "atgd_clean_edge_retention",
        "atgd_heterophilous_clean_retention",
    )
    return {
        "schema": SCHEMA,
        "phase": "test",
        "dataset": "snap-patents",
        "attack": "MetaAttack",
        "rate": rate,
        "tag": tag,
        "seeds": list(seeds),
        "protocol_audit": {
            "same_graph_fingerprint": next(iter(graph_fingerprints)),
            "same_attacked_graph_sha256": next(iter(attacked_hashes)),
            "same_clean_graph_sha256": next(iter(clean_hashes)),
            "same_backbone_config": json.loads(next(iter(common_backbone_configs))),
            "same_backbone_parameters_per_instance": next(iter(backbone_widths)),
            "poisoned_local_pi_non_degenerate": True,
            "test_used_for_model_selection": False,
        },
        "accuracy": {
            "atgd": _summary(atgd),
            "wgtl_same_backbone": _summary(wgtl),
            "paired": {
                **_summary(difference),
                "mean_percentage_points": float(100.0 * difference.mean()),
                "standard_error": standard_error,
                "confidence_interval_95": confidence_interval,
                "confidence_interval_95_percentage_points": [
                    100.0 * confidence_interval[0],
                    100.0 * confidence_interval[1],
                ],
                "paired_t_test_p_value": paired_p_value,
                "atgd_wins": int(np.count_nonzero(difference > 0)),
                "ties": int(np.count_nonzero(difference == 0)),
                "wgtl_wins": int(np.count_nonzero(difference < 0)),
            },
        },
        "atgd_edge_metrics": {
            key[len("atgd_") :]: _summary(row[key] for row in rows)
            for key in edge_keys
        },
        "per_seed": rows,
        "result_files": result_files,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", default="atgd_het/results")
    parser.add_argument("--rate", type=float, default=0.15)
    parser.add_argument("--seeds", type=_parse_seeds, default=list(range(15, 25)))
    parser.add_argument("--tag", default="frozen_h64d50lr3")
    parser.add_argument("--output")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    result = aggregate(
        Path(args.result_dir), rate=args.rate, seeds=args.seeds, tag=args.tag
    )
    if args.output:
        output = Path(args.output)
        _atomic_json(output, result)
        print(output)
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
