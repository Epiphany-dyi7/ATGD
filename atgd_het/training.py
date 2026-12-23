"""Training loops for fair snap-patents ATGD-Het/WGTL comparisons."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .model import ATGDHet, SVTDiagnostics


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    patience: int = 25
    min_epochs: int = 20
    lr: float = 5e-3
    weight_decay: float = 5e-4
    grad_clip: float = 5.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.min_epochs <= 0:
            raise ValueError("epochs and min_epochs must be positive")
        if self.patience < 0:
            raise ValueError("patience must be non-negative")
        if self.lr <= 0 or self.weight_decay < 0:
            raise ValueError("lr must be positive and weight_decay non-negative")


@dataclass(frozen=True)
class ATGDTrainConfig(TrainConfig):
    lr_adjacency: float = 2e-2
    inner_steps: int = 1
    outer_steps: int = 1
    adjacency_warmup_epochs: int = 10
    adjacency_classification_weight: float = 1.0
    branch_classification_weight: float = 0.25
    authenticity_weight: float = 0.25
    relation_weight: float = 0.20
    gate_prior_weight: float = 0.10
    fusion_prior_weight: float = 0.01
    positive_trust_target: float = 0.90
    authenticity_consistency_weight: float = 0.25
    authenticity_warmup_epochs: int = 5
    authenticity_trim_margin: float = 0.05
    minimum_trusted_fraction: float = 0.50
    pseudo_relation_confidence: float = 0.75
    svt_every: int = 20

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.lr_adjacency <= 0:
            raise ValueError("lr_adjacency must be positive")
        if self.inner_steps <= 0 or self.outer_steps < 0:
            raise ValueError("inner_steps must be positive and outer_steps non-negative")
        if self.adjacency_warmup_epochs < 0 or self.svt_every < 0:
            raise ValueError("warmup and svt_every must be non-negative")
        if self.authenticity_warmup_epochs < 0:
            raise ValueError("authenticity_warmup_epochs must be non-negative")
        for name in (
            "adjacency_classification_weight",
            "branch_classification_weight",
            "authenticity_weight",
            "relation_weight",
            "gate_prior_weight",
            "fusion_prior_weight",
            "authenticity_consistency_weight",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if not 0.5 <= self.positive_trust_target <= 1.0:
            raise ValueError("positive_trust_target must lie in [0.5, 1]")
        if not 0.0 <= self.authenticity_trim_margin < 1.0:
            raise ValueError("authenticity_trim_margin must lie in [0, 1)")
        if not 0.0 < self.minimum_trusted_fraction <= 1.0:
            raise ValueError("minimum_trusted_fraction must lie in (0, 1]")
        if not 0.0 <= self.pseudo_relation_confidence <= 1.0:
            raise ValueError("pseudo_relation_confidence must lie in [0, 1]")


@dataclass
class TrainingResult:
    method: str
    best_epoch: int
    best_valid_accuracy: float
    best_valid_loss: float
    elapsed_seconds: float
    history: List[Dict[str, float]] = field(default_factory=list)
    svt_diagnostics: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuthenticityLossTerms:
    """Robust self-supervised authenticity objective.

    ``trusted_fraction`` is the fraction of observed attacked-graph edges used
    as *weak* positive anchors. The remaining observed edges are deliberately
    unlabeled: in particular, MetaAttack additions are never blanket-labelled
    as trustworthy merely because they occur in the poisoned adjacency.
    """

    total: Tensor
    weak_positive: Tensor
    synthetic_negative: Tensor
    consistency: Tensor
    trusted_fraction: float


def robust_authenticity_loss(
    observed_logits: Tensor,
    observed_repeat_logits: Tensor,
    synthetic_negative_logits: Tensor,
    *,
    keep_fraction: float,
    positive_target: float,
    consistency_weight: float,
    use_weak_positives: bool,
    trim_margin: float,
    minimum_trusted_fraction: float,
) -> AuthenticityLossTerms:
    """Self-paced, trimmed edge-authenticity loss without clean/test labels.

    Synthetic, degree/role-matched non-edges are explicit corruption examples.
    Existing poisoned-graph edges are a positive-*unlabeled* mixture. After a
    warm-up, only their most stable/high-confidence subset is used as a weak
    positive anchor; the lowest-scoring tail remains unlabeled and can therefore
    contain attack additions. Two stochastic TSM views are kept consistent so
    selection is not driven by one dropout realization.
    """

    if observed_logits.ndim != 1 or observed_repeat_logits.shape != observed_logits.shape:
        raise ValueError("observed authenticity logits must have matching [E] shape")
    if synthetic_negative_logits.ndim != 1:
        raise ValueError("synthetic_negative_logits must have shape [E_negative]")
    if not 0.0 < keep_fraction <= 1.0:
        raise ValueError("keep_fraction must lie in (0, 1]")

    probability = observed_logits.sigmoid()
    repeat_probability = observed_repeat_logits.sigmoid()
    consistency = F.mse_loss(probability, repeat_probability)

    if synthetic_negative_logits.numel():
        synthetic_negative = F.binary_cross_entropy_with_logits(
            synthetic_negative_logits,
            torch.zeros_like(synthetic_negative_logits),
        )
    else:
        synthetic_negative = observed_logits.new_zeros(())

    weak_positive = observed_logits.new_zeros(())
    trusted_fraction = 0.0
    if use_weak_positives and observed_logits.numel():
        selected_fraction = max(
            minimum_trusted_fraction,
            min(1.0, keep_fraction - trim_margin),
        )
        selected_count = max(
            1, min(observed_logits.numel(), int(round(selected_fraction * observed_logits.numel())))
        )
        # Ranking is detached and averages two stochastic views. Gradients only
        # train logits after selection, avoiding a differentiable top-k shortcut.
        ranking = 0.5 * (probability.detach() + repeat_probability.detach())
        trusted_index = torch.topk(
            ranking, selected_count, largest=True, sorted=False
        ).indices
        target = torch.full_like(
            observed_logits[trusted_index], positive_target
        )
        weak_positive = F.binary_cross_entropy_with_logits(
            observed_logits[trusted_index], target
        )
        trusted_fraction = selected_count / observed_logits.numel()

    # Before the self-paced phase, negative corruptions and view consistency
    # shape the scorer while the classification/gate-budget losses act on
    # observed edges. No arbitrary observed edge is declared clean at init.
    anchor = synthetic_negative
    if use_weak_positives:
        anchor = 0.5 * (synthetic_negative + weak_positive)
    total = anchor + consistency_weight * consistency
    return AuthenticityLossTerms(
        total=total,
        weak_positive=weak_positive,
        synthetic_negative=synthetic_negative,
        consistency=consistency,
        trusted_fraction=trusted_fraction,
    )


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def accuracy(log_probs: Tensor, labels: Tensor, index: Tensor) -> float:
    if index.numel() == 0:
        return float("nan")
    prediction = log_probs[index].argmax(dim=1)
    return float((prediction == labels[index]).float().mean().item())


def _is_better(
    accuracy_value: float,
    loss_value: float,
    best_accuracy: float,
    best_loss: float,
) -> bool:
    return accuracy_value > best_accuracy + 1e-12 or (
        abs(accuracy_value - best_accuracy) <= 1e-12 and loss_value < best_loss
    )


def _clone_state(model: nn.Module) -> Dict[str, Tensor]:
    constant_buffers = set()
    if isinstance(model, ATGDHet):
        # These are immutable copies of the attacked input graph. Cloning the
        # 79 MiB observed adjacency at every improved validation checkpoint
        # serves no purpose; it remains resident in the live model.
        constant_buffers = {
            "estimator.observed_adjacency",
            "estimator.observed_degree",
        }
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if key not in constant_buffers
    }


def _restore_state(model: nn.Module, state: Dict[str, Tensor]) -> None:
    if isinstance(model, ATGDHet):
        incompatible = model.load_state_dict(state, strict=False)
        allowed_missing = {
            "estimator.observed_adjacency",
            "estimator.observed_degree",
        }
        unexpected_missing = set(incompatible.missing_keys).difference(allowed_missing)
        if unexpected_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                "invalid ATGD checkpoint: missing="
                f"{sorted(unexpected_missing)}, unexpected="
                f"{sorted(incompatible.unexpected_keys)}"
            )
    else:
        model.load_state_dict(state)


def fit_classifier(
    model: nn.Module,
    forward,
    labels: Tensor,
    train_index: Tensor,
    valid_index: Tensor,
    config: TrainConfig,
    *,
    method: str,
    auxiliary_loss_weight: float = 0.0,
) -> TrainingResult:
    """Train a baseline or WGTL model through a zero-argument forward closure."""

    set_seed(config.seed)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = -1
    best_state: Optional[Dict[str, Tensor]] = None
    history: List[Dict[str, float]] = []
    stale = 0
    started = time.perf_counter()

    for epoch in range(config.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = forward()
        loss = F.nll_loss(output.log_probs[train_index], labels[train_index])
        topology_loss = getattr(output, "topology_loss", None)
        if topology_loss is not None and auxiliary_loss_weight:
            loss = loss + auxiliary_loss_weight * topology_loss
        loss.backward()
        if config.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            evaluated = forward()
            valid_loss = float(
                F.nll_loss(
                    evaluated.log_probs[valid_index], labels[valid_index]
                ).item()
            )
            valid_accuracy = accuracy(evaluated.log_probs, labels, valid_index)
            train_accuracy = accuracy(evaluated.log_probs, labels, train_index)
        history.append(
            {
                "epoch": float(epoch),
                "loss": float(loss.detach().item()),
                "train_accuracy": train_accuracy,
                "valid_accuracy": valid_accuracy,
                "valid_loss": valid_loss,
            }
        )
        if _is_better(valid_accuracy, valid_loss, best_accuracy, best_loss):
            best_accuracy = valid_accuracy
            best_loss = valid_loss
            best_epoch = epoch
            best_state = _clone_state(model)
            stale = 0
        else:
            stale += 1
        if (
            epoch + 1 >= config.min_epochs
            and config.patience > 0
            and stale >= config.patience
        ):
            break

    if best_state is None:
        raise RuntimeError("training produced no validation checkpoint")
    _restore_state(model, best_state)
    return TrainingResult(
        method=method,
        best_epoch=best_epoch,
        best_valid_accuracy=best_accuracy,
        best_valid_loss=best_loss,
        elapsed_seconds=time.perf_counter() - started,
        history=history,
    )


def _set_estimator_trainable(model: ATGDHet, enabled: bool) -> None:
    model.estimator.estimated_adjacency.requires_grad_(enabled)


def _network_parameters(model: ATGDHet) -> List[nn.Parameter]:
    estimator_id = id(model.estimator.estimated_adjacency)
    return [parameter for parameter in model.parameters() if id(parameter) != estimator_id]


def _set_network_trainable(model: ATGDHet, enabled: bool) -> None:
    for parameter in _network_parameters(model):
        parameter.requires_grad_(enabled)


def _relation_targets(
    output,
    edge_index: Tensor,
    labels: Tensor,
    train_mask: Tensor,
    confidence_threshold: float,
) -> tuple[Tensor, Tensor]:
    """Return a train/pseudo-label relation mask without val/test labels."""

    with torch.no_grad():
        probabilities = output.log_probs.exp()
        confidence, pseudo = probabilities.max(dim=1)
        inferred = pseudo.clone()
        inferred[train_mask] = labels[train_mask]
        reliable = confidence >= confidence_threshold
        reliable[train_mask] = True
        u, v = edge_index
        # Require at least one supervised endpoint; this lets train labels
        # anchor pseudo relations while never reading validation/test labels.
        mask = reliable[u] & reliable[v] & (train_mask[u] | train_mask[v])
        target = (inferred[u] == inferred[v]).to(dtype=output.log_probs.dtype)
    return mask, target


def fit_atgd(
    model: ATGDHet,
    x: Tensor,
    edge_index: Tensor,
    topology_features: Tensor,
    labels: Tensor,
    train_index: Tensor,
    valid_index: Tensor,
    negative_edge_index: Tensor,
    negative_topology_features: Tensor,
    config: ATGDTrainConfig,
    *,
    attack_rate: float,
) -> TrainingResult:
    """Alternating ATGD-Het optimization using labels from train nodes only."""

    set_seed(config.seed)
    network_parameters = _network_parameters(model)
    network_optimizer = torch.optim.Adam(
        network_parameters, lr=config.lr, weight_decay=config.weight_decay
    )
    adjacency_optimizer = torch.optim.SGD(
        [model.estimator.estimated_adjacency], lr=config.lr_adjacency
    )
    train_mask = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    train_mask[train_index] = True
    target_keep = min(max(1.0 - float(attack_rate), 0.5), 1.0)

    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = -1
    best_state: Optional[Dict[str, Tensor]] = None
    history: List[Dict[str, float]] = []
    svt_history: List[Dict[str, Any]] = []
    stale = 0
    started = time.perf_counter()

    for epoch in range(config.epochs):
        _set_estimator_trainable(model, False)
        _set_network_trainable(model, True)
        authenticity_terms: Optional[AuthenticityLossTerms] = None
        branch_classification = x.new_zeros(())
        for _ in range(config.inner_steps):
            model.train()
            network_optimizer.zero_grad(set_to_none=True)
            output = model(x, edge_index, topology_features)
            classification = F.nll_loss(
                output.log_probs[train_index], labels[train_index]
            )
            # Deep supervision prevents the adaptive fusion gate from starving
            # either graph channel.  Both branches therefore remain competent
            # fallbacks before their node-wise logits are combined.
            branch_classification = 0.5 * (
                F.cross_entropy(
                    output.clean_logits[train_index], labels[train_index]
                )
                + F.cross_entropy(
                    output.original_logits[train_index], labels[train_index]
                )
            )

            negative_scores = model.tsm(
                x, negative_edge_index, negative_topology_features
            )
            repeated_observed_scores = model.tsm(x, edge_index, topology_features)
            authenticity_terms = robust_authenticity_loss(
                output.edge_scores.trust_logits,
                repeated_observed_scores.trust_logits,
                negative_scores.trust_logits,
                keep_fraction=target_keep,
                positive_target=config.positive_trust_target,
                consistency_weight=config.authenticity_consistency_weight,
                use_weak_positives=(epoch >= config.authenticity_warmup_epochs),
                trim_margin=config.authenticity_trim_margin,
                minimum_trusted_fraction=config.minimum_trusted_fraction,
            )
            authenticity = authenticity_terms.total
            relation_mask, relation_target = _relation_targets(
                output,
                edge_index,
                labels,
                train_mask,
                config.pseudo_relation_confidence,
            )
            if bool(relation_mask.any()):
                relation = F.binary_cross_entropy_with_logits(
                    output.edge_scores.relation_logits[relation_mask],
                    relation_target[relation_mask],
                )
            else:
                relation = classification.new_zeros(())
            gate_prior = (
                output.edge_scores.soft_gate.mean() - target_keep
            ).square()
            fusion_prior = (
                output.fusion_alpha.squeeze(1) - output.local_sensitivity.detach()
            ).square().mean()
            loss = (
                classification
                + config.branch_classification_weight * branch_classification
                + config.authenticity_weight * authenticity
                + config.relation_weight * relation
                + config.gate_prior_weight * gate_prior
                + config.fusion_prior_weight * fusion_prior
            )
            loss.backward()
            if config.grad_clip > 0:
                nn.utils.clip_grad_norm_(network_parameters, config.grad_clip)
            network_optimizer.step()

        # Adam retains its moments, but the just-used gradient tensors are not
        # needed by the adjacency phase. Releasing them matters because the TSM
        # and two filter-bank branches are both present in ATGD-Het.
        network_optimizer.zero_grad(set_to_none=True)

        structure_value = 0.0
        if epoch >= config.adjacency_warmup_epochs and config.outer_steps:
            _set_estimator_trainable(model, True)
            # Fixed network weights still provide a differentiable
            # classification path S -> messages -> logits, but disabling their
            # parameter gradients avoids accumulating a second, unused set of
            # gradients during the adjacency-only step.
            _set_network_trainable(model, False)
            for _ in range(config.outer_steps):
                model.eval()
                adjacency_optimizer.zero_grad(set_to_none=True)
                output_adj = model(x, edge_index, topology_features)
                structure = model.structure_loss_terms(output_adj)
                adjacency_classification = F.nll_loss(
                    output_adj.log_probs[train_index], labels[train_index]
                )
                adjacency_loss = (
                    config.adjacency_classification_weight
                    * adjacency_classification
                    + structure.total
                )
                adjacency_loss.backward()
                if config.grad_clip > 0:
                    nn.utils.clip_grad_norm_(
                        [model.estimator.estimated_adjacency], config.grad_clip
                    )
                adjacency_optimizer.step()
                model.estimator.project_constraints_()
                structure_value = float(structure.total.detach().item())

            do_svt = config.svt_every > 0 and (
                (epoch + 1 - config.adjacency_warmup_epochs) % config.svt_every == 0
            )
            diagnostics: Optional[SVTDiagnostics] = model.estimator.proximal_step_(
                config.lr_adjacency,
                nuclear_weight=(
                    model.config.adjacency.nuclear_weight if do_svt else 0.0
                ),
                seed=config.seed + epoch,
            )
            if diagnostics is not None:
                row = asdict(diagnostics)
                row["epoch"] = epoch
                svt_history.append(row)

            # The dense S gradient is roughly 79 MiB on snap-patents. Do not
            # carry it through validation and the next network-only phase.
            adjacency_optimizer.zero_grad(set_to_none=True)
            _set_network_trainable(model, True)

        _set_estimator_trainable(model, False)
        model.eval()
        with torch.no_grad():
            evaluated = model(x, edge_index, topology_features)
            valid_loss = float(
                F.nll_loss(
                    evaluated.log_probs[valid_index], labels[valid_index]
                ).item()
            )
            valid_accuracy = accuracy(evaluated.log_probs, labels, valid_index)
            train_accuracy = accuracy(evaluated.log_probs, labels, train_index)
            mean_gate = float(evaluated.edge_scores.soft_gate.mean().item())
            mean_alpha = float(evaluated.fusion_alpha.mean().item())
        history.append(
            {
                "epoch": float(epoch),
                "loss": float(loss.detach().item()),
                "branch_classification_loss": float(
                    branch_classification.detach().item()
                ),
                "train_accuracy": train_accuracy,
                "valid_accuracy": valid_accuracy,
                "valid_loss": valid_loss,
                "mean_gate": mean_gate,
                "mean_alpha": mean_alpha,
                "structure_loss": structure_value,
                "authenticity_loss": float(
                    authenticity_terms.total.detach().item()
                    if authenticity_terms is not None
                    else 0.0
                ),
                "authenticity_weak_positive": float(
                    authenticity_terms.weak_positive.detach().item()
                    if authenticity_terms is not None
                    else 0.0
                ),
                "authenticity_synthetic_negative": float(
                    authenticity_terms.synthetic_negative.detach().item()
                    if authenticity_terms is not None
                    else 0.0
                ),
                "authenticity_consistency": float(
                    authenticity_terms.consistency.detach().item()
                    if authenticity_terms is not None
                    else 0.0
                ),
                "authenticity_trusted_fraction": float(
                    authenticity_terms.trusted_fraction
                    if authenticity_terms is not None
                    else 0.0
                ),
            }
        )
        if _is_better(valid_accuracy, valid_loss, best_accuracy, best_loss):
            best_accuracy = valid_accuracy
            best_loss = valid_loss
            best_epoch = epoch
            best_state = _clone_state(model)
            stale = 0
        else:
            stale += 1
        if (
            epoch + 1 >= config.min_epochs
            and config.patience > 0
            and stale >= config.patience
        ):
            break

    if best_state is None:
        raise RuntimeError("ATGD training produced no validation checkpoint")
    _restore_state(model, best_state)
    _set_estimator_trainable(model, True)
    _set_network_trainable(model, True)
    return TrainingResult(
        method="atgd-het",
        best_epoch=best_epoch,
        best_valid_accuracy=best_accuracy,
        best_valid_loss=best_loss,
        elapsed_seconds=time.perf_counter() - started,
        history=history,
        svt_diagnostics=svt_history,
    )


__all__ = [
    "ATGDTrainConfig",
    "AuthenticityLossTerms",
    "TrainConfig",
    "TrainingResult",
    "accuracy",
    "fit_atgd",
    "fit_classifier",
    "robust_authenticity_loss",
    "set_seed",
]
