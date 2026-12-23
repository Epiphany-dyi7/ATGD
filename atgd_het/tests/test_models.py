"""Forward/backward integration tests for ATGD-Het and fair WGTL."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from atgd_het.model import (
    ATGDHet,
    ATGDHetConfig,
    DenseAdjacencyConfig,
    HeterophilyFilterBank,
    HeterophilyFilterConfig,
    TSMConfig,
)
from atgd_het.wgtl import WGTLComparator, WGTLConfig


def tiny_atgd_config() -> ATGDHetConfig:
    return ATGDHetConfig(
        in_channels=5,
        hidden_channels=8,
        out_channels=2,
        topology_dim=7,
        tsm=TSMConfig(
            node_channels=4,
            edge_channels=8,
            dropout=0.0,
            trust_prior=0.8,
            relation_prior=0.3,
            gate_temperature=1.0,
        ),
        filter_bank=HeterophilyFilterConfig(
            dropout=0.0,
            relation_strength=0.75,
            use_layer_norm=True,
        ),
        adjacency=DenseAdjacencyConfig(
            l1_weight=1e-2,
            nuclear_weight=2e-2,
            degree_retention_weight=0.1,
            reconstruction_weight=1.0,
            suspicious_removal_weight=0.1,
            svt_rank=3,
            svt_oversampling=1,
            svt_power_iterations=0,
        ),
    )


def test_atgd_forward_backward_and_proximal_constraints(tiny_graph_tensors) -> None:
    values = tiny_graph_tensors
    torch.manual_seed(17)
    model = ATGDHet(values["dense_adjacency"], tiny_atgd_config())
    output = model(
        values["features"], values["edge_index"], values["topology_features"]
    )

    assert output.log_probs.shape == (12, 2)
    assert output.logits.shape == (12, 2)
    assert output.clean_logits.shape == (12, 2)
    assert output.original_logits.shape == (12, 2)
    assert output.fusion_alpha.shape == (12, 1)
    assert output.fusion_path_weight.shape == torch.Size([])
    assert output.edge_scores.trust_probability.shape == (12,)
    assert torch.all((output.fusion_alpha >= 0) & (output.fusion_alpha <= 1))
    assert 0.0 < float(output.fusion_path_weight) < 1.0
    assert torch.all((output.edge_scores.soft_gate >= 0) & (output.edge_scores.soft_gate <= 1))

    structure = model.structure_loss_terms(output)
    objective = F.nll_loss(
        output.log_probs[values["train_index"]],
        values["labels"][values["train_index"]],
    ) + structure.total
    objective.backward()
    classifier_gradient = model.clean_classifier.weight.grad
    adjacency_gradient = model.estimator.estimated_adjacency.grad
    fusion_path_gradient = model.fusion_path_logit.grad
    assert classifier_gradient is not None and torch.isfinite(classifier_gradient).all()
    assert adjacency_gradient is not None and torch.isfinite(adjacency_gradient).all()
    assert fusion_path_gradient is not None and torch.isfinite(fusion_path_gradient)
    assert float(classifier_gradient.abs().sum()) > 0.0
    assert float(adjacency_gradient.abs().sum()) > 0.0
    assert float(fusion_path_gradient.abs()) > 0.0

    diagnostics = model.estimator.proximal_step_(step_size=0.1, seed=11)
    estimated = model.estimator.estimated_adjacency.detach()
    assert diagnostics is not None
    assert torch.allclose(estimated, estimated.T, atol=1e-6)
    assert torch.count_nonzero(torch.diagonal(estimated)) == 0
    assert float(estimated.min()) >= 0.0
    assert float(estimated.max()) <= 1.0


def test_wgtl_uses_injected_filter_bank_and_backpropagates(tiny_graph_tensors) -> None:
    values = tiny_graph_tensors
    filter_config = HeterophilyFilterConfig(
        dropout=0.0,
        relation_strength=0.75,
        use_layer_norm=True,
    )
    backbone = HeterophilyFilterBank(5, 8, filter_config)
    model = WGTLComparator(
        backbone,
        WGTLConfig(
            hidden_channels=8,
            out_channels=2,
            local_topology_dim=4,
            global_topology_dim=4,
            dropout=0.0,
            topology_loss_weight=0.1,
        ),
    )
    generator = torch.Generator().manual_seed(31)
    local_topology = torch.randn(12, 4, generator=generator)
    global_topology = torch.randn(4, generator=generator)
    edge_weight = torch.ones(values["edge_index"].shape[1])

    output = model(
        values["features"],
        values["edge_index"],
        edge_weight,
        local_topology,
        global_topology,
    )
    assert model.graph_backbone is backbone
    assert output.log_probs.shape == (12, 2)
    assert output.graph_embedding.shape == (12, 8)
    assert output.attention.shape == (12, 3)
    assert torch.allclose(output.attention.sum(dim=1), torch.ones(12), atol=1e-6)
    assert output.topology_loss.ndim == 0

    loss = F.nll_loss(
        output.log_probs[values["train_index"]],
        values["labels"][values["train_index"]],
    ) + 0.1 * output.topology_loss
    loss.backward()
    gradient = backbone.input_projection.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert float(gradient.abs().sum()) > 0.0
