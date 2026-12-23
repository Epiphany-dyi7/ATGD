"""Core modules for a heterophily-aware, original-identity ATGD.

This module deliberately keeps the three defining pieces of the original ATGD:

* a topology sensitivity module (TSM),
* a learnable dense adjacency with L1/nuclear proximal updates, and
* purified/original graph dual channels with adaptive fusion.

The dense adjacency is used by the estimator and randomized SVT only.  Message
passing uses a canonical undirected ``edge_index`` (one ``u < v`` entry per
candidate edge) and ``index_add_``.  This distinction matters on snap-patents:
the dense estimator preserves the original method, while propagation remains
linear in the selected candidate support.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


_EPS = 1e-12


@dataclass
class TSMConfig:
    """Configuration of the authenticity/relation two-head TSM."""

    node_channels: int = 32
    edge_channels: int = 64
    dropout: float = 0.2
    trust_prior: float = 0.90
    # snap-patents is strongly heterophilous; callers evaluating a different
    # graph should estimate this prior from train-train edges only.
    relation_prior: float = 0.15
    gate_threshold: float = 0.50
    gate_temperature: float = 1.0
    topology_layer_norm: bool = False

    def __post_init__(self) -> None:
        if self.node_channels <= 0 or self.edge_channels <= 0:
            raise ValueError("TSM channel widths must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("TSM dropout must be in [0, 1).")
        if self.gate_temperature <= 0:
            raise ValueError("gate_temperature must be positive.")
        _validate_probability("trust_prior", self.trust_prior, open_interval=True)
        _validate_probability(
            "relation_prior", self.relation_prior, open_interval=True
        )
        _validate_probability(
            "gate_threshold", self.gate_threshold, open_interval=True
        )


@dataclass
class HeterophilyFilterConfig:
    """Configuration shared by ATGD-Het and fair WGTL comparators."""

    dropout: float = 0.5
    relation_strength: float = 1.0
    self_loop_weight: float = 1.0
    use_layer_norm: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("filter-bank dropout must be in [0, 1).")
        if not 0.0 <= self.relation_strength <= 1.0:
            raise ValueError("relation_strength must be in [0, 1].")
        if self.self_loop_weight < 0.0:
            raise ValueError("self_loop_weight must be non-negative.")


@dataclass
class DenseAdjacencyConfig:
    """Dense structure-estimator and proximal-update configuration.

    ``svt_rank`` is the retained rank of the randomized truncated SVD.  The
    returned diagnostics flag when that rank truncates a singular value still
    above the shrinkage threshold; callers can then increase the rank instead
    of silently treating the approximation as exact full SVT.
    """

    l1_weight: float = 5e-4
    nuclear_weight: float = 1.5
    degree_retention_weight: float = 0.1
    reconstruction_weight: float = 1.0
    suspicious_removal_weight: float = 0.1
    default_trust: float = 1.0
    svt_rank: int = 64
    svt_oversampling: int = 8
    svt_power_iterations: int = 1
    svt_seed: int = 0
    strict_svt_rank: bool = False
    clamp_min: float = 0.0
    clamp_max: float = 1.0

    def __post_init__(self) -> None:
        non_negative = {
            "l1_weight": self.l1_weight,
            "nuclear_weight": self.nuclear_weight,
            "degree_retention_weight": self.degree_retention_weight,
            "reconstruction_weight": self.reconstruction_weight,
            "suspicious_removal_weight": self.suspicious_removal_weight,
        }
        for name, value in non_negative.items():
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        _validate_probability("default_trust", self.default_trust)
        if self.svt_rank <= 0 or self.svt_oversampling < 0:
            raise ValueError("svt_rank must be positive and oversampling non-negative.")
        if self.svt_power_iterations < 0:
            raise ValueError("svt_power_iterations must be non-negative.")
        if self.clamp_min > self.clamp_max:
            raise ValueError("clamp_min cannot exceed clamp_max.")


@dataclass
class ATGDHetConfig:
    """Top-level model configuration."""

    in_channels: int
    hidden_channels: int
    out_channels: int
    topology_dim: int = 7
    enforce_canonical_edges: bool = True
    tsm: TSMConfig = field(default_factory=TSMConfig)
    filter_bank: HeterophilyFilterConfig = field(
        default_factory=HeterophilyFilterConfig
    )
    adjacency: DenseAdjacencyConfig = field(default_factory=DenseAdjacencyConfig)

    def __post_init__(self) -> None:
        if self.in_channels <= 0 or self.hidden_channels <= 0 or self.out_channels <= 0:
            raise ValueError("model channel widths must be positive.")
        if self.topology_dim <= 0:
            raise ValueError("topology_dim must be positive.")


@dataclass
class EdgeScores:
    """Per-candidate-edge output of the TSM."""

    trust_logits: Tensor
    trust_probability: Tensor
    soft_gate: Tensor
    relation_logits: Tensor
    relation_probability: Tensor


@dataclass
class SVTDiagnostics:
    """Diagnostics for randomized rank-truncated singular-value thresholding."""

    requested_rank: int
    sketch_rank: int
    retained_rank: int
    threshold: float
    leading_singular_value: float
    boundary_singular_value: float
    rank_saturated: bool


@dataclass
class AdjacencyLossTerms:
    """Differentiable structure losses; L1/nuclear terms are proximal."""

    reconstruction: Tensor
    suspicious_removal: Tensor
    degree_retention: Tensor
    total: Tensor

    def as_dict(self) -> Dict[str, Tensor]:
        return {
            "reconstruction": self.reconstruction,
            "suspicious_removal": self.suspicious_removal,
            "degree_retention": self.degree_retention,
            "total": self.total,
        }


@dataclass
class ATGDHetOutput:
    """Forward result used by the training and analysis runners."""

    log_probs: Tensor
    logits: Tensor
    clean_logits: Tensor
    original_logits: Tensor
    fusion_alpha: Tensor
    fusion_path_weight: Tensor
    edge_scores: EdgeScores
    clean_edge_weight: Tensor
    estimated_edge_weight: Tensor
    original_edge_weight: Tensor
    local_sensitivity: Tensor
    degree_retention_loss: Tensor
    edge_index: Tensor


def _validate_probability(name: str, value: float, *, open_interval: bool = False) -> None:
    lower_ok = value > 0.0 if open_interval else value >= 0.0
    upper_ok = value < 1.0 if open_interval else value <= 1.0
    if not (lower_ok and upper_ok):
        interval = "(0, 1)" if open_interval else "[0, 1]"
        raise ValueError(f"{name} must be in {interval}; got {value}.")


def _probability_logit(value: float) -> float:
    _validate_probability("probability", value, open_interval=True)
    return math.log(value / (1.0 - value))


def validate_canonical_undirected_edges(
    edge_index: Tensor, num_nodes: int
) -> None:
    """Validate one ``u < v`` entry per undirected edge.

    Duplicate detection is intentionally left to preprocessing, where it is
    paid once.  This inexpensive check catches self-loops, reverse COO entries,
    negative endpoints, and endpoints outside the graph during every forward.
    """

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}."
        )
    if edge_index.dtype != torch.long:
        raise TypeError(f"edge_index must be torch.long, got {edge_index.dtype}.")
    if edge_index.numel() == 0:
        return
    source, target = edge_index
    if int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes:
        raise ValueError("edge_index contains an endpoint outside [0, num_nodes).")
    if not bool(torch.all(source < target)):
        raise ValueError(
            "Expected canonical undirected edges with source < target and no "
            "reverse duplicate. Canonicalize the graph once during loading."
        )


def canonicalize_undirected_edges(
    edge_index: Tensor,
    edge_features: Optional[Tensor] = None,
    *,
    num_nodes: Optional[int] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Canonicalize a directed/bidirectional COO and average duplicate features.

    Self-loops are discarded because all propagation layers add self messages
    implicitly without constructing a dense identity matrix.
    """

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E].")
    if edge_index.dtype != torch.long:
        raise TypeError("edge_index must be torch.long.")
    if edge_features is not None and edge_features.shape[0] != edge_index.shape[1]:
        raise ValueError("edge_features and edge_index disagree on E.")
    if edge_index.numel() == 0:
        empty = edge_index.new_empty((2, 0))
        empty_features = None
        if edge_features is not None:
            empty_features = edge_features.new_empty((0,) + edge_features.shape[1:])
        return empty, empty_features

    u = torch.minimum(edge_index[0], edge_index[1])
    v = torch.maximum(edge_index[0], edge_index[1])
    keep = u != v
    u, v = u[keep], v[keep]
    kept_features = edge_features[keep] if edge_features is not None else None

    if num_nodes is None:
        num_nodes = int(v.max()) + 1 if v.numel() else 0
    if num_nodes <= 0 and v.numel():
        raise ValueError("num_nodes must be positive for a non-empty graph.")
    if v.numel() and (int(u.min()) < 0 or int(v.max()) >= num_nodes):
        raise ValueError("edge_index contains an endpoint outside [0, num_nodes).")

    key = u * num_nodes + v
    unique_key, inverse = torch.unique(key, sorted=True, return_inverse=True)
    canonical = torch.stack(
        (torch.div(unique_key, num_nodes, rounding_mode="floor"), unique_key % num_nodes)
    )

    if kept_features is None:
        return canonical, None

    flat = kept_features.reshape(kept_features.shape[0], -1)
    averaged = flat.new_zeros((unique_key.numel(), flat.shape[1]))
    averaged.index_add_(0, inverse, flat)
    counts = flat.new_zeros(unique_key.numel())
    counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=flat.dtype))
    averaged = averaged / counts.clamp_min(1).unsqueeze(1)
    return canonical, averaged.reshape((unique_key.numel(),) + kept_features.shape[1:])


def canonical_incident_sum(
    edge_index: Tensor, edge_value: Tensor, num_nodes: int
) -> Tensor:
    """Sum scalar canonical-edge values at both endpoints."""

    if edge_value.ndim != 1 or edge_value.shape[0] != edge_index.shape[1]:
        raise ValueError("edge_value must have shape [E].")
    result = edge_value.new_zeros(num_nodes)
    if edge_value.numel():
        result.index_add_(0, edge_index[0], edge_value)
        result.index_add_(0, edge_index[1], edge_value)
    return result


def symmetric_normalized_propagate(
    x: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor,
    *,
    degree_edge_weight: Optional[Tensor] = None,
    self_loop_weight: float = 1.0,
) -> Tensor:
    """Symmetric normalized propagation over canonical undirected edges.

    ``degree_edge_weight`` can be non-negative while ``edge_weight`` is signed.
    This is used for relation-aware heterophily propagation: normalization uses
    the trustworthy graph magnitude and messages may have a learned sign.
    Self-loops are applied algebraically, so no dense diagonal is allocated.
    """

    if x.ndim != 2:
        raise ValueError("x must have shape [N, F].")
    if edge_weight.ndim != 1 or edge_weight.shape[0] != edge_index.shape[1]:
        raise ValueError("edge_weight must have shape [E].")
    if degree_edge_weight is None:
        degree_edge_weight = edge_weight.abs()
    if degree_edge_weight.shape != edge_weight.shape:
        raise ValueError("degree_edge_weight must have shape [E].")
    if self_loop_weight < 0:
        raise ValueError("self_loop_weight must be non-negative.")

    degree = canonical_incident_sum(
        edge_index, degree_edge_weight.abs(), x.shape[0]
    ).add(self_loop_weight)
    inv_sqrt = degree.clamp_min(_EPS).rsqrt()
    scaled_x = x * inv_sqrt.unsqueeze(1)
    output = x.new_zeros(x.shape)

    if edge_weight.numel():
        u, v = edge_index
        output.index_add_(0, u, edge_weight.unsqueeze(1) * scaled_x[v])
        output.index_add_(0, v, edge_weight.unsqueeze(1) * scaled_x[u])

    output = output * inv_sqrt.unsqueeze(1)
    if self_loop_weight:
        output = output + self_loop_weight * degree.reciprocal().unsqueeze(1) * x
    return output


class TopologySensitivityModule(nn.Module):
    """TSM with separate edge-authenticity and edge-relation heads.

    The authenticity head decides whether an edge should survive purification.
    The relation head decides whether a retained edge should carry low-pass or
    heterophilous/contrastive messages.  This separation prevents a legitimate
    cross-label edge from being equated with an adversarial edge.
    """

    def __init__(self, in_channels: int, topology_dim: int, config: TSMConfig):
        super().__init__()
        if topology_dim <= 0:
            raise ValueError("topology_dim must be positive.")
        self.config = config
        self.topology_dim = topology_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(in_channels, config.node_channels),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.node_channels, config.node_channels),
        )
        # ``topology.compute_topology_features`` already standardizes each
        # proxy across edges, matching original ATGD. Per-edge LayerNorm is
        # optional because it discards the absolute magnitude of all proxies.
        self.topology_norm = (
            nn.LayerNorm(topology_dim)
            if config.topology_layer_norm
            else nn.Identity()
        )
        edge_input = 3 * config.node_channels + topology_dim
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_input, config.edge_channels),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.edge_channels, config.edge_channels),
            nn.ReLU(),
        )
        self.trust_head = nn.Linear(config.edge_channels, 1)
        self.relation_head = nn.Linear(config.edge_channels, 1)
        self.reset_output_priors()

    def reset_output_priors(self) -> None:
        # Zero weights make the configured priors exact before edge supervision;
        # subsequent gradients still train both heads normally.
        nn.init.zeros_(self.trust_head.weight)
        nn.init.constant_(self.trust_head.bias, _probability_logit(self.config.trust_prior))
        nn.init.zeros_(self.relation_head.weight)
        nn.init.constant_(
            self.relation_head.bias,
            _probability_logit(self.config.relation_prior),
        )

    def forward(
        self, x: Tensor, edge_index: Tensor, topology_features: Tensor
    ) -> EdgeScores:
        if topology_features.ndim != 2:
            raise ValueError("topology_features must have shape [E, topology_dim].")
        if topology_features.shape != (edge_index.shape[1], self.topology_dim):
            raise ValueError(
                "topology_features must align with edge_index and topology_dim."
            )
        h = self.node_encoder(x)
        u, v = edge_index
        endpoint_features = torch.cat(
            (h[u] + h[v], (h[u] - h[v]).abs(), h[u] * h[v]), dim=1
        )
        topology = self.topology_norm(topology_features.to(dtype=h.dtype))
        edge_hidden = self.edge_encoder(torch.cat((endpoint_features, topology), dim=1))
        trust_logits = self.trust_head(edge_hidden).squeeze(1)
        relation_logits = self.relation_head(edge_hidden).squeeze(1)
        trust_probability = trust_logits.sigmoid()
        relation_probability = relation_logits.sigmoid()

        threshold_logit = _probability_logit(self.config.gate_threshold)
        # A logit-space gate retains the full open interval (0, 1). A
        # probability-space sigmoid would cap the attainable gate for every
        # finite temperature (e.g. at 0.924 for threshold=.5, T=.2).
        soft_gate = torch.sigmoid(
            (trust_logits - threshold_logit) / self.config.gate_temperature
        )
        return EdgeScores(
            trust_logits=trust_logits,
            trust_probability=trust_probability,
            soft_gate=soft_gate,
            relation_logits=relation_logits,
            relation_probability=relation_probability,
        )


class HeterophilyFilterBank(nn.Module):
    """Sparse ego/one-hop/two-hop/high-pass heterophily filter bank.

    This class is public so ATGD and WGTL can share exactly the same backbone in
    controlled comparisons.  ``edge_index`` is canonical undirected; messages
    are generated in both directions internally.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        config: Optional[HeterophilyFilterConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config or HeterophilyFilterConfig()
        self.input_projection = nn.Linear(in_channels, hidden_channels)
        self.bank_mixer = nn.Linear(4 * hidden_channels, hidden_channels)
        self.norm = (
            nn.LayerNorm(hidden_channels)
            if self.config.use_layer_norm
            else nn.Identity()
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor],
        relation_probability: Optional[Tensor] = None,
    ) -> Tensor:
        if edge_weight is None:
            edge_weight = x.new_ones(edge_index.shape[1])
        if relation_probability is not None and relation_probability.shape != edge_weight.shape:
            raise ValueError("relation_probability must have shape [E].")

        ego = F.relu(self.input_projection(x))
        if relation_probability is None:
            relation_multiplier = torch.ones_like(edge_weight)
        else:
            signed_relation = 2.0 * relation_probability - 1.0
            strength = self.config.relation_strength
            relation_multiplier = (1.0 - strength) + strength * signed_relation
        routed_weight = edge_weight * relation_multiplier

        one_hop = symmetric_normalized_propagate(
            ego,
            edge_index,
            routed_weight,
            degree_edge_weight=edge_weight.abs(),
            self_loop_weight=self.config.self_loop_weight,
        )
        two_hop = symmetric_normalized_propagate(
            one_hop,
            edge_index,
            routed_weight,
            degree_edge_weight=edge_weight.abs(),
            self_loop_weight=self.config.self_loop_weight,
        )
        high_pass = ego - one_hop
        hidden = self.bank_mixer(torch.cat((ego, one_hop, two_hop, high_pass), dim=1))
        hidden = F.relu(self.norm(hidden))
        return F.dropout(hidden, self.config.dropout, training=self.training)


def randomized_truncated_svt(
    matrix: Tensor,
    *,
    threshold: float,
    rank: int,
    oversampling: int = 8,
    power_iterations: int = 1,
    seed: int = 0,
) -> Tuple[Tensor, SVTDiagnostics]:
    """Randomized partial singular-value thresholding.

    The input is projected to a randomized symmetric subspace, whose small
    ``q x q`` core is diagonalized. Soft-thresholding is applied to the leading
    ``rank`` directions and the unobserved spectral tail is left unchanged.
    Preserving that tail is important: replacing the whole matrix by a low-rank
    reconstruction would silently set every omitted singular direction to zero
    and can erase a sparse graph in one update. No dense ``N x N`` SVD is
    performed. ``rank_saturated`` warns that additional above-threshold
    directions probably remain, so this is a conservative partial proximal
    update rather than a claim of exact full SVT.
    """

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")
    if threshold < 0:
        raise ValueError("threshold must be non-negative.")
    if rank <= 0:
        raise ValueError("rank must be positive.")
    if oversampling < 0 or power_iterations < 0:
        raise ValueError("oversampling and power_iterations must be non-negative.")

    n = matrix.shape[0]
    retained_cap = min(rank, n)
    sketch_rank = min(n, retained_cap + oversampling)
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(seed)
    omega = torch.randn(
        n,
        sketch_rank,
        dtype=matrix.dtype,
        device=matrix.device,
        generator=generator,
    )

    symmetric_matrix = 0.5 * (matrix + matrix.transpose(0, 1))
    q, _ = torch.linalg.qr(symmetric_matrix @ omega, mode="reduced")
    for _ in range(power_iterations):
        q, _ = torch.linalg.qr(
            symmetric_matrix @ (symmetric_matrix @ q), mode="reduced"
        )

    core = q.transpose(0, 1) @ (symmetric_matrix @ q)
    core = 0.5 * (core + core.transpose(0, 1))
    eigenvalues, core_vectors = torch.linalg.eigh(core)
    order = eigenvalues.abs().argsort(descending=True)
    eigenvalues = eigenvalues[order]
    core_vectors = core_vectors[:, order]
    sketched_singular_values = eigenvalues.abs()

    eigenvalues = eigenvalues[:retained_cap]
    basis = q @ core_vectors[:, :retained_cap]
    shrunk_magnitude = (eigenvalues.abs() - threshold).clamp_min(0.0)
    positive = shrunk_magnitude > 0
    # Exact SVT subtracts sign(lambda) * min(|lambda|, threshold) in every
    # spectral direction.  We apply that correction only in the randomized
    # leading subspace and preserve the unresolved tail instead of deleting it.
    correction_eigenvalues = eigenvalues.sign() * torch.minimum(
        eigenvalues.abs(), eigenvalues.new_full(eigenvalues.shape, threshold)
    )
    approximation = symmetric_matrix - (
        basis * correction_eigenvalues
    ) @ basis.transpose(0, 1)
    leading = (
        float(sketched_singular_values[0].detach())
        if sketched_singular_values.numel()
        else 0.0
    )
    if retained_cap < sketched_singular_values.numel():
        # Oversampling estimates the largest singular value omitted from the
        # returned rank-r update. It is a useful saturation warning, but cannot
        # certify anything about the spectrum outside the randomized subspace.
        boundary = float(sketched_singular_values[retained_cap].detach())
        rank_saturated = boundary > threshold * (1.0 + 1e-4)
    elif retained_cap < n:
        # Without an oversampled value, sigma_r > threshold means the omitted
        # tail cannot be certified as inactive.
        boundary = (
            float(sketched_singular_values[-1].detach())
            if sketched_singular_values.numel()
            else 0.0
        )
        rank_saturated = boundary > threshold * (1.0 + 1e-4)
    else:
        boundary = 0.0
        rank_saturated = False
    diagnostics = SVTDiagnostics(
        requested_rank=rank,
        sketch_rank=sketch_rank,
        retained_rank=int(positive.sum().item()),
        threshold=float(threshold),
        leading_singular_value=leading,
        boundary_singular_value=boundary,
        rank_saturated=rank_saturated,
    )
    return approximation, diagnostics


class DenseAdjacencyEstimator(nn.Module):
    """Original-ATGD dense adjacency estimator with scalable proximal updates."""

    def __init__(self, initial_adjacency: Tensor, config: DenseAdjacencyConfig):
        super().__init__()
        if initial_adjacency.layout != torch.strided:
            initial_adjacency = initial_adjacency.to_dense()
        if initial_adjacency.ndim != 2 or initial_adjacency.shape[0] != initial_adjacency.shape[1]:
            raise ValueError("initial_adjacency must be square.")
        if not initial_adjacency.is_floating_point():
            initial_adjacency = initial_adjacency.float()
        initial = 0.5 * (initial_adjacency + initial_adjacency.transpose(0, 1))
        initial = initial.clamp(config.clamp_min, config.clamp_max).clone()
        initial.fill_diagonal_(0.0)

        self.config = config
        self.estimated_adjacency = nn.Parameter(initial.clone())
        self.register_buffer("observed_adjacency", initial)
        self.register_buffer("observed_degree", initial.sum(dim=1))

    @property
    def num_nodes(self) -> int:
        return self.estimated_adjacency.shape[0]

    def forward(self) -> Tensor:
        return self.estimated_adjacency

    def estimated_edge_weights(self, edge_index: Tensor) -> Tensor:
        u, v = edge_index
        return 0.5 * (
            self.estimated_adjacency[u, v] + self.estimated_adjacency[v, u]
        )

    def original_edge_weights(self, edge_index: Tensor) -> Tensor:
        u, v = edge_index
        return 0.5 * (
            self.observed_adjacency[u, v] + self.observed_adjacency[v, u]
        )

    def reconstruction_loss(
        self,
        edge_index: Tensor,
        trust_probability: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Trust-weighted dense reconstruction and suspicious-edge removal.

        The dense default term anchors entries not present in the candidate
        support. Candidate-pair corrections make trusted observed edges costly
        to change, while the second term encourages removal of low-trust
        observed edges. No dense trust matrix is materialized.
        """

        if trust_probability.shape != (edge_index.shape[1],):
            raise ValueError("trust_probability must have shape [E].")
        difference = self.estimated_adjacency - self.observed_adjacency
        default_trust = self.config.default_trust
        reconstruction = default_trust * difference.square().mean()

        if edge_index.shape[1]:
            u, v = edge_index
            pair_difference_sq = 0.5 * (
                difference[u, v].square() + difference[v, u].square()
            )
            # Each canonical pair represents two entries in the dense mean.
            correction = 2.0 * (
                (trust_probability - default_trust) * pair_difference_sq
            ).sum() / difference.numel()
            reconstruction = reconstruction + correction

            observed_pair = self.original_edge_weights(edge_index).clamp_min(0.0)
            estimated_pair = self.estimated_edge_weights(edge_index)
            observed_mask = observed_pair > 0
            if bool(observed_mask.any()):
                suspicious_removal = (
                    (1.0 - trust_probability[observed_mask])
                    * observed_pair[observed_mask]
                    * estimated_pair[observed_mask].square()
                ).mean()
            else:
                suspicious_removal = difference.new_zeros(())
        else:
            suspicious_removal = difference.new_zeros(())
        return reconstruction, suspicious_removal

    def degree_retention_loss(
        self,
        edge_index: Tensor,
        edge_weight: Tensor,
        *,
        target_degree: Optional[Tensor] = None,
    ) -> Tensor:
        """Relative L1 degree drift of the graph actually used for propagation."""

        degree = canonical_incident_sum(
            edge_index, edge_weight.clamp_min(0.0), self.num_nodes
        )
        target = self.observed_degree if target_degree is None else target_degree
        if target.shape != degree.shape:
            raise ValueError("target_degree must have shape [N].")
        scale = target.abs().clamp_min(1.0)
        return ((degree - target).abs() / scale).mean()

    def loss_terms(
        self,
        edge_index: Tensor,
        trust_probability: Tensor,
        clean_edge_weight: Tensor,
    ) -> AdjacencyLossTerms:
        reconstruction, suspicious_removal = self.reconstruction_loss(
            edge_index, trust_probability
        )
        degree_retention = self.degree_retention_loss(
            edge_index, clean_edge_weight
        )
        total = (
            self.config.reconstruction_weight * reconstruction
            + self.config.suspicious_removal_weight * suspicious_removal
            + self.config.degree_retention_weight * degree_retention
        )
        return AdjacencyLossTerms(
            reconstruction=reconstruction,
            suspicious_removal=suspicious_removal,
            degree_retention=degree_retention,
            total=total,
        )

    @torch.no_grad()
    def project_constraints_(self) -> None:
        """Project to a symmetric, zero-diagonal, bounded adjacency."""

        value = self.estimated_adjacency.data
        value = 0.5 * (value + value.transpose(0, 1))
        value.clamp_(self.config.clamp_min, self.config.clamp_max)
        value.fill_diagonal_(0.0)
        self.estimated_adjacency.copy_(value)

    @torch.no_grad()
    def proximal_step_(
        self,
        step_size: float,
        *,
        l1_weight: Optional[float] = None,
        nuclear_weight: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Optional[SVTDiagnostics]:
        """Apply conservative randomized partial SVT, then L1 shrinkage."""

        if step_size < 0:
            raise ValueError("step_size must be non-negative.")
        l1 = self.config.l1_weight if l1_weight is None else l1_weight
        nuclear = (
            self.config.nuclear_weight if nuclear_weight is None else nuclear_weight
        )
        if l1 < 0 or nuclear < 0:
            raise ValueError("proximal regularization weights must be non-negative.")

        value = 0.5 * (
            self.estimated_adjacency.data
            + self.estimated_adjacency.data.transpose(0, 1)
        )
        diagnostics: Optional[SVTDiagnostics] = None
        if nuclear > 0 and step_size > 0:
            value, diagnostics = randomized_truncated_svt(
                value,
                threshold=step_size * nuclear,
                rank=self.config.svt_rank,
                oversampling=self.config.svt_oversampling,
                power_iterations=self.config.svt_power_iterations,
                seed=self.config.svt_seed if seed is None else seed,
            )
            if diagnostics.rank_saturated and self.config.strict_svt_rank:
                raise RuntimeError(
                    "SVT rank is saturated: the boundary singular value "
                    f"{diagnostics.boundary_singular_value:.6g} exceeds the "
                    f"threshold {diagnostics.threshold:.6g}. Increase svt_rank."
                )

        if l1 > 0 and step_size > 0:
            threshold = step_size * l1
            value = value.sign() * (value.abs() - threshold).clamp_min(0.0)

        value.clamp_(self.config.clamp_min, self.config.clamp_max)
        value.fill_diagonal_(0.0)
        self.estimated_adjacency.copy_(value)
        return diagnostics


class ATGDHet(nn.Module):
    """Heterophily-aware ATGD retaining the original three-module identity."""

    def __init__(self, initial_adjacency: Tensor, config: ATGDHetConfig):
        super().__init__()
        self.config = config
        self.estimator = DenseAdjacencyEstimator(initial_adjacency, config.adjacency)
        self.tsm = TopologySensitivityModule(
            config.in_channels, config.topology_dim, config.tsm
        )
        self.clean_filter_bank = HeterophilyFilterBank(
            config.in_channels, config.hidden_channels, config.filter_bank
        )
        self.original_filter_bank = HeterophilyFilterBank(
            config.in_channels, config.hidden_channels, config.filter_bank
        )
        # Match the normalization/dropout classifier head used by both fair
        # controls.  Keeping only a bare Linear here made the ATGD original
        # channel an unnecessarily weaker version of the same backbone.
        self.clean_output_norm = nn.LayerNorm(config.hidden_channels)
        self.original_output_norm = nn.LayerNorm(config.hidden_channels)
        self.clean_output_dropout = nn.Dropout(config.filter_bank.dropout)
        self.original_output_dropout = nn.Dropout(config.filter_bank.dropout)
        self.clean_classifier = nn.Linear(config.hidden_channels, config.out_channels)
        self.original_classifier = nn.Linear(
            config.hidden_channels, config.out_channels
        )
        self.fused_output_norm = nn.LayerNorm(config.hidden_channels)
        self.fused_output_dropout = nn.Dropout(config.filter_bank.dropout)
        self.fused_classifier = nn.Linear(
            config.hidden_channels, config.out_channels
        )
        # Blend embedding-level and legacy logit-level dual-channel fusion.
        # A scalar keeps the extra flexibility auditable and avoids a large
        # node-specific gating network on the small labelled split.
        self.fusion_path_logit = nn.Parameter(torch.zeros(()))
        fusion_input = 3 * config.hidden_channels + 1
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input, config.hidden_channels),
            nn.ReLU(),
            nn.Linear(config.hidden_channels, 1),
            nn.Sigmoid(),
        )

    @property
    def num_nodes(self) -> int:
        return self.estimator.num_nodes

    def _local_sensitivity(
        self,
        edge_index: Tensor,
        original_edge_weight: Tensor,
        clean_edge_weight: Tensor,
    ) -> Tensor:
        magnitude = original_edge_weight.abs()
        total = canonical_incident_sum(edge_index, magnitude, self.num_nodes)
        # Candidate non-edges do not reduce the measured exposure to observed
        # perturbations; only retained mass on an observed edge counts here.
        observed_mask = (magnitude > 0).to(clean_edge_weight.dtype)
        retained = canonical_incident_sum(
            edge_index,
            clean_edge_weight.abs() * observed_mask,
            self.num_nodes,
        )
        sensitivity = 1.0 - (retained / total.clamp_min(_EPS)).clamp(max=1.0)
        return torch.where(total > 0, sensitivity, torch.zeros_like(sensitivity))

    def structure_loss_terms(self, output: ATGDHetOutput) -> AdjacencyLossTerms:
        """Return the differentiable non-proximal structure objective."""

        return self.estimator.loss_terms(
            output.edge_index,
            output.edge_scores.trust_probability,
            output.clean_edge_weight,
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        topology_features: Tensor,
    ) -> ATGDHetOutput:
        if x.ndim != 2 or x.shape[0] != self.num_nodes:
            raise ValueError(
                f"x must have shape [{self.num_nodes}, F], got {tuple(x.shape)}."
            )
        if self.config.enforce_canonical_edges:
            validate_canonical_undirected_edges(edge_index, self.num_nodes)
        if edge_index.device != x.device or topology_features.device != x.device:
            raise ValueError("x, edge_index, and topology_features must share a device.")

        edge_scores = self.tsm(x, edge_index, topology_features)
        estimated_edge_weight = self.estimator.estimated_edge_weights(edge_index)
        original_edge_weight = self.estimator.original_edge_weights(edge_index)
        clean_edge_weight = estimated_edge_weight * edge_scores.soft_gate

        # Separate branches begin at their input projections; no attacked first
        # layer is shared with the purified channel.
        clean_hidden = self.clean_filter_bank(
            x,
            edge_index,
            clean_edge_weight,
            edge_scores.relation_probability,
        )
        original_hidden = self.original_filter_bank(
            x,
            edge_index,
            original_edge_weight,
            # The complement channel is a genuine untouched-graph fallback.
            # Relation routing belongs only to the purified channel; otherwise
            # one TSM error would corrupt both paths simultaneously.
            None,
        )
        clean_logits = self.clean_classifier(
            self.clean_output_dropout(self.clean_output_norm(clean_hidden))
        )
        original_logits = self.original_classifier(
            self.original_output_dropout(self.original_output_norm(original_hidden))
        )

        local_sensitivity = self._local_sensitivity(
            edge_index, original_edge_weight, clean_edge_weight
        )
        fusion_input = torch.cat(
            (
                clean_hidden,
                original_hidden,
                (clean_hidden - original_hidden).abs(),
                local_sensitivity.unsqueeze(1),
            ),
            dim=1,
        )
        fusion_alpha = self.fusion(fusion_input)
        branch_fused_logits = (
            fusion_alpha * clean_logits
            + (1.0 - fusion_alpha) * original_logits
        )
        fused_hidden = (
            fusion_alpha * clean_hidden
            + (1.0 - fusion_alpha) * original_hidden
        )
        embedding_fused_logits = self.fused_classifier(
            self.fused_output_dropout(self.fused_output_norm(fused_hidden))
        )
        fusion_path_weight = self.fusion_path_logit.sigmoid()
        logits = (
            fusion_path_weight * embedding_fused_logits
            + (1.0 - fusion_path_weight) * branch_fused_logits
        )
        degree_retention = self.estimator.degree_retention_loss(
            edge_index, clean_edge_weight
        )

        return ATGDHetOutput(
            log_probs=F.log_softmax(logits, dim=1),
            logits=logits,
            clean_logits=clean_logits,
            original_logits=original_logits,
            fusion_alpha=fusion_alpha,
            fusion_path_weight=fusion_path_weight,
            edge_scores=edge_scores,
            clean_edge_weight=clean_edge_weight,
            estimated_edge_weight=estimated_edge_weight,
            original_edge_weight=original_edge_weight,
            local_sensitivity=local_sensitivity,
            degree_retention_loss=degree_retention,
            edge_index=edge_index,
        )


__all__ = [
    "ATGDHet",
    "ATGDHetConfig",
    "ATGDHetOutput",
    "AdjacencyLossTerms",
    "DenseAdjacencyConfig",
    "DenseAdjacencyEstimator",
    "EdgeScores",
    "HeterophilyFilterBank",
    "HeterophilyFilterConfig",
    "SVTDiagnostics",
    "TSMConfig",
    "TopologySensitivityModule",
    "canonical_incident_sum",
    "canonicalize_undirected_edges",
    "randomized_truncated_svt",
    "symmetric_normalized_propagate",
    "validate_canonical_undirected_edges",
]
