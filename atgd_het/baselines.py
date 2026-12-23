"""Same-backbone node-classification baselines for ATGD-Het experiments."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn
import torch.nn.functional as F

from .model import HeterophilyFilterBank


@dataclass(frozen=True)
class ClassifierOutput:
    logits: Tensor
    log_probs: Tensor
    hidden: Tensor


class FilterBankClassifier(nn.Module):
    """Classifier using the exported ATGD-Het heterophily filter bank."""

    def __init__(
        self,
        backbone: HeterophilyFilterBank,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(
        self, x: Tensor, edge_index: Tensor, edge_weight: Tensor
    ) -> ClassifierOutput:
        hidden = self.backbone(x, edge_index, edge_weight)
        logits = self.classifier(hidden)
        return ClassifierOutput(
            logits=logits,
            log_probs=F.log_softmax(logits, dim=1),
            hidden=hidden,
        )


__all__ = ["ClassifierOutput", "FilterBankClassifier"]
