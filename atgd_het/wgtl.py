"""WGTL comparison head built on the same backbone family as ATGD-Het.

The upstream WGTL H2GCN implementation creates a ``2500 -> N * hidden``
linear layer for the global persistence image.  That layer has hundreds of
millions of parameters on the downsampled snap-patents graph and makes a fair
CPU comparison impractical.  This module keeps the method-level ingredients
that matter for the comparison--local/global persistence-image encodings,
learned attention fusion, and a differentiable topology regularizer--while the
graph encoder is injected by the experiment runner.  Injecting the encoder is
intentional: WGTL and ATGD-Het then use the same heterophily-filter architecture
and hyperparameters.  ATGD still has its method-specific two graph channels;
the runner records that distinction explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class WGTLConfig:
    """Configuration for :class:`WGTLComparator`."""

    hidden_channels: int
    out_channels: int
    local_topology_dim: int
    global_topology_dim: int
    dropout: float = 0.5
    topology_loss_weight: float = 1e-3

    def __post_init__(self) -> None:
        if self.hidden_channels <= 0 or self.out_channels <= 0:
            raise ValueError("hidden_channels and out_channels must be positive")
        if self.local_topology_dim <= 0 or self.global_topology_dim <= 0:
            raise ValueError("topology dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.topology_loss_weight < 0.0:
            raise ValueError("topology_loss_weight must be non-negative")


@dataclass(frozen=True)
class WGTLOutput:
    """Forward result and the auxiliary differentiable topology loss."""

    logits: Tensor
    log_probs: Tensor
    graph_embedding: Tensor
    local_topology_embedding: Tensor
    global_topology_embedding: Tensor
    attention: Tensor
    topology_loss: Tensor


class _TopologyEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.network(value)


class WGTLComparator(nn.Module):
    """Persistence-image WGTL head with an injected graph backbone.

    ``graph_backbone`` must return one ``[num_nodes, hidden_channels]`` tensor
    and accept ``(x, edge_index, edge_weight)``.  ATGD-Het's exported
    ``HeterophilyFilterBank`` satisfies that contract.
    """

    def __init__(self, graph_backbone: nn.Module, config: WGTLConfig) -> None:
        super().__init__()
        self.graph_backbone = graph_backbone
        self.config = config
        hidden = config.hidden_channels
        self.local_encoder = _TopologyEncoder(
            config.local_topology_dim, hidden, config.dropout
        )
        self.global_encoder = _TopologyEncoder(
            config.global_topology_dim, hidden, config.dropout
        )
        self.source_attention = nn.Sequential(
            nn.Linear(hidden, max(hidden // 2, 1)),
            nn.Tanh(),
            nn.Linear(max(hidden // 2, 1), 1, bias=False),
        )
        self.local_decoder = nn.Linear(hidden, config.local_topology_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, config.out_channels),
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor],
        local_topology: Tensor,
        global_topology: Tensor,
    ) -> WGTLOutput:
        if local_topology.ndim != 2 or local_topology.shape[0] != x.shape[0]:
            raise ValueError("local_topology must have shape [num_nodes, channels]")
        if local_topology.shape[1] != self.config.local_topology_dim:
            raise ValueError("local_topology width does not match WGTLConfig")
        if global_topology.ndim == 1:
            global_topology = global_topology.unsqueeze(0)
        if global_topology.shape != (1, self.config.global_topology_dim):
            raise ValueError("global_topology must have shape [global_topology_dim]")

        # The comparison runner is CPU-only today, but keeping the injected-head
        # contract device agnostic prevents an otherwise opaque mixed-device
        # failure when the same model is moved to CUDA later.  Reuse the cast
        # local tensor as the reconstruction target as well, so the auxiliary
        # loss never silently promotes to float64.
        local_topology = local_topology.to(device=x.device, dtype=x.dtype)
        global_topology = global_topology.to(device=x.device, dtype=x.dtype)

        graph_embedding = self.graph_backbone(x, edge_index, edge_weight)
        if graph_embedding.shape != (x.shape[0], self.config.hidden_channels):
            raise ValueError(
                "graph_backbone must return [num_nodes, hidden_channels]"
            )
        local_embedding = self.local_encoder(local_topology)
        global_embedding = self.global_encoder(global_topology).expand(
            x.shape[0], -1
        )

        sources = torch.stack(
            (graph_embedding, local_embedding, global_embedding), dim=1
        )
        attention_logits = self.source_attention(sources).squeeze(-1)
        attention = torch.softmax(attention_logits, dim=1)
        fused = torch.sum(sources * attention.unsqueeze(-1), dim=1)
        logits = self.classifier(fused)

        reconstructed = self.local_decoder(local_embedding)
        topology_loss = F.smooth_l1_loss(reconstructed, local_topology)
        return WGTLOutput(
            logits=logits,
            log_probs=F.log_softmax(logits, dim=1),
            graph_embedding=graph_embedding,
            local_topology_embedding=local_embedding,
            global_topology_embedding=global_embedding,
            attention=attention,
            topology_loss=topology_loss,
        )


def pool_persistence_images(images: Tensor, output_size: int = 10) -> Tensor:
    """Compress ``[N, H, W]`` persistence images to ``[N, output_size**2]``.

    Pooling is deterministic and parameter-free, so it can be performed once
    before training.  It avoids repeatedly processing the 11.4 million pixels
    of snap-patents' local persistence images on every epoch.
    """

    if images.ndim == 2:
        images = images.unsqueeze(0)
    if images.ndim != 3:
        raise ValueError("images must have shape [N, H, W] or [H, W]")
    if output_size <= 0:
        raise ValueError("output_size must be positive")
    pooled = F.adaptive_avg_pool2d(images.unsqueeze(1), (output_size, output_size))
    return pooled.flatten(1)
