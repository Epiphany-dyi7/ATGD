"""Short CPU training-loop smoke tests, including adjacency/SVT updates."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from atgd_het.baselines import FilterBankClassifier
from atgd_het.model import HeterophilyFilterBank, HeterophilyFilterConfig, ATGDHet
from atgd_het.topology import pair_topology_features, sample_synthetic_non_edges
from atgd_het.training import (
    ATGDTrainConfig,
    TrainConfig,
    fit_atgd,
    fit_classifier,
    robust_authenticity_loss,
)
from atgd_het.wgtl import WGTLComparator, WGTLConfig

from .test_models import tiny_atgd_config


def test_trimmed_authenticity_leaves_bottom_observed_edges_unlabelled() -> None:
    observed = torch.tensor(
        [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], requires_grad=True
    )
    # An identical, detached second view makes the consistency gradient zero,
    # isolating exactly which observed edges receive weak-positive supervision.
    repeated = observed.detach().clone()
    synthetic = torch.tensor([-0.5, 0.5], requires_grad=True)
    terms = robust_authenticity_loss(
        observed,
        repeated,
        synthetic,
        keep_fraction=0.5,
        positive_target=0.9,
        consistency_weight=0.75,
        use_weak_positives=True,
        trim_margin=0.1,
        minimum_trusted_fraction=0.25,
    )
    terms.total.backward()

    # round((0.5 - 0.1) * 6) selects only the two largest/stablest logits.
    assert terms.trusted_fraction == pytest.approx(2.0 / 6.0)
    assert torch.equal(observed.grad[:4], torch.zeros(4))
    assert torch.all(observed.grad[4:].abs() > 0)
    assert synthetic.grad is not None and torch.all(synthetic.grad.abs() > 0)


def test_short_baseline_and_wgtl_training(tiny_graph_tensors) -> None:
    values = tiny_graph_tensors
    edge_weight = torch.ones(values["edge_index"].shape[1])
    filter_config = HeterophilyFilterConfig(dropout=0.0, relation_strength=0.75)

    baseline = FilterBankClassifier(
        HeterophilyFilterBank(5, 8, filter_config),
        hidden_channels=8,
        out_channels=2,
        dropout=0.0,
    )
    baseline_result = fit_classifier(
        baseline,
        lambda: baseline(values["features"], values["edge_index"], edge_weight),
        values["labels"],
        values["train_index"],
        values["valid_index"],
        TrainConfig(epochs=2, min_epochs=1, patience=0, lr=1e-2, seed=5),
        method="filter-bank",
    )
    assert len(baseline_result.history) == 2
    assert 0.0 <= baseline_result.best_valid_accuracy <= 1.0

    generator = torch.Generator().manual_seed(37)
    local_topology = torch.randn(12, 4, generator=generator)
    global_topology = torch.randn(4, generator=generator)
    wgtl = WGTLComparator(
        HeterophilyFilterBank(5, 8, filter_config),
        WGTLConfig(
            hidden_channels=8,
            out_channels=2,
            local_topology_dim=4,
            global_topology_dim=4,
            dropout=0.0,
            topology_loss_weight=0.1,
        ),
    )
    wgtl_result = fit_classifier(
        wgtl,
        lambda: wgtl(
            values["features"],
            values["edge_index"],
            edge_weight,
            local_topology,
            global_topology,
        ),
        values["labels"],
        values["train_index"],
        values["valid_index"],
        TrainConfig(epochs=2, min_epochs=1, patience=0, lr=1e-2, seed=5),
        method="wgtl",
        auxiliary_loss_weight=0.1,
    )
    assert len(wgtl_result.history) == 2
    assert 0.0 <= wgtl_result.best_valid_accuracy <= 1.0


def test_short_atgd_training_updates_adjacency_and_runs_svt(tiny_graph_tensors) -> None:
    values = tiny_graph_tensors
    topology = values["topology"]
    negative_edges = sample_synthetic_non_edges(
        values["adjacency"], values["edge_index"].shape[1], seed=41
    )
    negative_raw, _, _ = pair_topology_features(
        values["adjacency"], negative_edges, pagerank=topology.pagerank
    )
    negative_features = topology.stats.transform(negative_raw)

    model = ATGDHet(values["dense_adjacency"], tiny_atgd_config())
    initial_adjacency = model.estimator.estimated_adjacency.detach().clone()
    result = fit_atgd(
        model,
        values["features"],
        values["edge_index"],
        values["topology_features"],
        values["labels"],
        values["train_index"],
        values["valid_index"],
        torch.from_numpy(negative_edges).long(),
        torch.from_numpy(np.asarray(negative_features)).float(),
        ATGDTrainConfig(
            epochs=2,
            min_epochs=1,
            patience=0,
            lr=1e-2,
            lr_adjacency=5e-2,
            weight_decay=0.0,
            inner_steps=1,
            outer_steps=1,
            adjacency_warmup_epochs=0,
            svt_every=1,
            seed=13,
        ),
        attack_rate=0.1,
    )

    assert len(result.history) == 2
    assert len(result.svt_diagnostics) == 2
    assert 0.0 <= result.best_valid_accuracy <= 1.0
    assert model.estimator.estimated_adjacency.requires_grad
    assert not torch.allclose(
        model.estimator.estimated_adjacency.detach(), initial_adjacency
    )
