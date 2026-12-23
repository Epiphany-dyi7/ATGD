"""Read-only and deterministic tests for paired MetaAttack aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from atgd_het.summarize_meta_results import SCHEMA, aggregate


COMMON_CONFIG = {
    "hidden": 8,
    "dropout": 0.0,
    "lr": 0.01,
    "weight_decay": 0.0,
    "epochs": 2,
    "min_epochs": 1,
    "patience": 0,
    "relation_strength": 0.75,
}


def _paired_result(method: str, seed: int, accuracy: float) -> dict:
    result = {
        "phase": "test",
        "method": method,
        "rate": 0.15,
        "seed": seed,
        "graph": {"fingerprint": "same-graph"},
        "attack": {
            "attacked_sha256": "same-attacked-graph",
            "clean_sha256": "same-clean-graph",
        },
        "backbone_audit": {
            "config": {"kind": "heterophily-filter-bank", "hidden": 8},
            "parameters_per_instance": [123],
        },
        "split_manifest": f"split-seed-{seed}.json",
        "config": dict(COMMON_CONFIG),
        "node_metrics": {"accuracy": accuracy},
        "training": {"best_valid_accuracy": accuracy - 0.01},
    }
    if method == "atgd":
        result["edge_metrics"] = {
            "detection": {"roc_auc": 0.8, "average_precision": 0.7},
            "retention": {
                "attack_addition_removal": 0.6,
                "clean_edge_retention": 0.9,
                "heterophilous_clean_retention": 0.85,
            },
        }
    else:
        result["topology_audit"] = {
            "uses_clean_topology_oracle": False,
            "local_is_degenerate": False,
        }
    return result


def _write_pair(root: Path, seed: int, atgd: float, wgtl: float) -> None:
    test_dir = root / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    for method, accuracy in (("atgd", atgd), ("wgtl", wgtl)):
        path = test_dir / f"test_{method}_meta_r0.15_s{seed}_mini.json"
        with path.open("w", encoding="utf-8") as stream:
            json.dump(
                _paired_result(method, seed, accuracy),
                stream,
                sort_keys=True,
            )


def test_paired_aggregate_is_deterministic_and_read_only(tmp_path: Path) -> None:
    _write_pair(tmp_path, seed=1, atgd=0.70, wgtl=0.60)
    _write_pair(tmp_path, seed=2, atgd=0.75, wgtl=0.70)
    source_paths = sorted((tmp_path / "test").glob("test_*.json"))
    before = {
        path: (path.read_bytes(), path.stat().st_mtime_ns) for path in source_paths
    }

    first = aggregate(tmp_path, rate=0.15, seeds=[1, 2], tag="mini")
    second = aggregate(tmp_path, rate=0.15, seeds=[1, 2], tag="mini")
    after = {
        path: (path.read_bytes(), path.stat().st_mtime_ns) for path in source_paths
    }

    assert first == second
    assert before == after
    assert first["schema"] == SCHEMA
    assert first["seeds"] == [1, 2]
    assert first["accuracy"]["atgd"]["mean"] == pytest.approx(0.725)
    assert first["accuracy"]["wgtl_same_backbone"]["mean"] == pytest.approx(0.65)
    assert first["accuracy"]["paired"]["mean"] == pytest.approx(0.075)
    assert first["accuracy"]["paired"]["atgd_wins"] == 2
    assert first["protocol_audit"]["test_used_for_model_selection"] is False
