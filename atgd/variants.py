"""Component ablations and full-batch backbone adapters for ATGD."""
import torch
from torch import nn
from torch.nn import functional as F

from .utils import GraphConvolution


class NoScorer(nn.Module):
    """The historical no-TSM ablation sends the observed graph to both paths."""
    disabled = True

    def forward(self, x, adj):
        return None, None


class SingleChannel(nn.Module):
    def __init__(self, inputs, hidden, classes, dropout):
        super().__init__()
        self.first = GraphConvolution(inputs, hidden)
        self.last = GraphConvolution(hidden, classes)
        self.dropout = dropout

    def forward(self, x, selected, observed, score):
        h = F.dropout(self.first(x, selected).relu(), self.dropout, self.training)
        return F.log_softmax(self.last(h, selected), dim=1), x.new_ones((1, 1))


class Fusion(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, statistic):
        if self.mode == 'equal':
            return torch.full_like(statistic, .5)
        return statistic


class MeanSAGE(nn.Module):
    """Two mean-aggregation layers on nonzero support, including input loops."""
    def __init__(self, inputs, hidden, classes, dropout):
        super().__init__()
        self.first = nn.Linear(2 * inputs, hidden)
        self.last = nn.Linear(2 * hidden, classes)
        self.dropout = dropout

    def forward(self, x, adj):
        support = (adj.T != 0).to(x.dtype)
        mean = support / support.sum(1, keepdim=True).clamp_min(1)
        h = self.first(torch.cat([x, mean @ x], dim=1)).relu()
        h = F.dropout(h, self.dropout, self.training)
        return self.last(torch.cat([h, mean @ h], dim=1))


class Attention(nn.Module):
    """Additive GAT attention, normalized per destination and head."""
    def __init__(self, inputs, width, heads, dropout):
        super().__init__()
        self.linear = nn.Linear(inputs, width * heads, bias=False)
        self.source = nn.Parameter(torch.empty(heads, width))
        self.target = nn.Parameter(torch.empty(heads, width))
        self.bias = nn.Parameter(torch.zeros(heads * width))
        self.dropout = dropout
        for w in (self.linear.weight, self.source, self.target):
            nn.init.xavier_uniform_(w)

    def forward(self, x, adj):
        src, dst = adj.nonzero(as_tuple=True)
        h = self.linear(x).reshape(len(x), *self.source.shape)
        scores = (h * self.source).sum(-1)[src] + (h * self.target).sum(-1)[dst]
        scores = F.leaky_relu(scores, .2)
        index = dst[:, None].expand_as(scores)
        maxima = x.new_full((len(x), scores.shape[1]), -torch.inf)
        maxima.scatter_reduce_(0, index, scores.detach(), reduce='amax')
        weights = (scores - maxima[dst]).exp()
        sums = torch.zeros_like(maxima).scatter_add_(0, index, weights)
        weights = F.dropout(weights / sums[dst], self.dropout, self.training)
        out = torch.zeros_like(h).index_add_(0, dst, weights.unsqueeze(-1) * h[src])
        return out.flatten(1) + self.bias


class DualBackbone(nn.Module):
    def __init__(self, kind, inputs, hidden, classes, dropout):
        super().__init__()
        self.dropout = dropout
        self.shared = None
        if kind == 'gat':
            self.shared = Attention(inputs, hidden, 8, dropout)
            self.selected = Attention(hidden * 8, classes, 1, dropout)
            self.observed = Attention(hidden * 8, classes, 1, dropout)
        else:
            self.selected = MeanSAGE(inputs, hidden, classes, dropout)
            self.observed = MeanSAGE(inputs, hidden, classes, dropout)
        self.alpha_net = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Sigmoid())

    def forward(self, x, selected, observed, score):
        if self.shared is not None:
            x = F.dropout(F.elu(self.shared(x, observed)), self.dropout, self.training)
        alpha = self.alpha_net(score.reshape(1, 1))
        logits = alpha * self.selected(x, selected) + (1 - alpha) * self.observed(x, observed)
        return F.log_softmax(logits, dim=1), alpha


def build_classifier(args, nfeat, device, default):
    variant = getattr(args, 'variant', 'full')
    dimensions = nfeat, args.hidden, args.num_class, args.dropout
    if variant == 'single':
        return SingleChannel(*dimensions)
    if variant in ('gat', 'graphsage'):
        return DualBackbone(variant, *dimensions)
    model = default(*dimensions, device)
    fusion = getattr(args, 'fusion', 'mlp')
    if fusion != 'mlp':
        model.alpha_net = Fusion(fusion)
    return model
