import numpy as np
import scipy.sparse as sp
import torch
from torch import nn, optim
import torch.nn.functional as F

class PRBCDGraphGenerator:
    """Generate an undirected structural attack with a clean-graph GCN surrogate."""

    def __init__(self, seed, device):
        self.seed = seed
        self.device = device

    def generate(self, adj, features, labels, idx_train, ptb_rate):
        clean_adj = sp.csr_matrix(adj, copy=True)
        clean_adj.sum_duplicates()
        clean_adj.eliminate_zeros()
        n_nodes = clean_adj.shape[0]
        if clean_adj.shape[1] != n_nodes or (clean_adj != clean_adj.T).nnz:
            raise ValueError('PR-BCD requires a square, undirected adjacency matrix.')

        # PR-BCD flips unordered pairs of distinct nodes; self-loops stay fixed.
        if not np.isfinite(ptb_rate) or ptb_rate < 0:
            raise ValueError('PR-BCD requires a finite, non-negative ptb_rate.')
        budget = int(ptb_rate * sp.triu(clean_adj, k=1).nnz)
        if budget == 0:
            return clean_adj
        possible_edges = n_nodes * (n_nodes - 1) // 2
        if budget > possible_edges:
            raise ValueError(f'PR-BCD budget {budget} exceeds {possible_edges} possible edges.')

        try:
            from torch_geometric.contrib.nn import PRBCDAttack
            from torch_geometric.nn import GCNConv
        except ImportError as exc:
            raise ImportError('Generating a PR-BCD attack requires PyTorch Geometric '
                              'with torch_geometric.contrib.nn.PRBCDAttack.') from exc

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        x = torch.as_tensor(features.toarray() if sp.issparse(features) else features,
                            dtype=torch.float32, device=self.device)
        edge_index = torch.as_tensor(np.stack(clean_adj.nonzero()), dtype=torch.long,
                                     device=self.device)
        # Encode classes from training labels alone, including when IDs are non-contiguous.
        classes, train_labels = np.unique(labels[idx_train], return_inverse=True)
        if classes.size < 2:
            raise ValueError('PR-BCD requires at least two classes among training nodes.')
        idx_train = torch.as_tensor(idx_train, dtype=torch.long, device=self.device)
        train_labels = torch.as_tensor(train_labels, dtype=torch.long, device=self.device)

        class SurrogateGCN(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = GCNConv(x.size(1), 16, cached=False)
                self.conv2 = GCNConv(16, classes.size, cached=False)

            def forward(self, x, edge_index, edge_weight=None):
                x = F.relu(self.conv1(x, edge_index, edge_weight))
                x = F.dropout(x, p=0.5, training=self.training)
                return self.conv2(x, edge_index, edge_weight)

        surrogate = SurrogateGCN().to(self.device)
        optimizer = optim.Adam(surrogate.parameters(), lr=0.01, weight_decay=5e-4)
        for _ in range(200):
            optimizer.zero_grad()
            loss = F.cross_entropy(surrogate(x, edge_index)[idx_train], train_labels)
            loss.backward()
            optimizer.step()

        surrogate.eval().requires_grad_(False)
        with torch.no_grad():
            attack_labels = surrogate(x, edge_index).argmax(dim=1)
            attack_labels[idx_train] = train_labels

        # PyG samples with replacement, so allow more draws than the flip budget.
        block_size = max(min(20_000, 2 * possible_edges), 4 * budget + 1)
        attacker = PRBCDAttack(surrogate, block_size=block_size, is_undirected=True,
                              epochs_resampling=100 if budget < possible_edges else 0)
        perturbed_edges, _ = attacker.attack(x, edge_index, attack_labels, budget=budget)
        row, col = perturbed_edges.detach().cpu().numpy()
        return sp.csr_matrix((np.ones(row.size, dtype=np.float32), (row, col)),
                             shape=clean_adj.shape)
