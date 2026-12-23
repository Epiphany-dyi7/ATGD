"""ATGD edge scoring, graph estimation and dual-channel classification."""
import time
from copy import deepcopy

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .utils import GraphConvolution, PGD, prox_operators


def accuracy(output, labels):
    return output.argmax(1).eq(labels).double().mean()


class TopologicalSensitivityModule(nn.Module):
    """TSM module: to calculate edge sensitivity scores based on topological features"""

    def __init__(self, nfeat, nhid=64, similarity=False):
        super().__init__()
        self.similarity = similarity
        self.node_transform = nn.Sequential(
            nn.Linear(nfeat, nhid),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(nhid, nhid // 2)
        )

        # edge sensitivity scorer
        self.edge_scorer = nn.Sequential(
            nn.Linear(nhid + (2 if similarity else 7), nhid),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(nhid, 1)
        )

        self.use_approx = True # use proxy algorithm for betweenness centrality

    def _precompute_global_features(self, G, k=50):
        print("Computing edge betweenness centrality...")
        n_nodes = G.number_of_nodes()
        if self.use_approx and n_nodes > 1000:
            print("Using approximate betweenness centrality...")
            edge_betweenness = nx.edge_betweenness_centrality(G, k=min(k, n_nodes))
        else:
            edge_betweenness = nx.edge_betweenness_centrality(G)
        print("Computing PageRank...")
        pagerank = nx.pagerank(G)
        return {
            'edge_betweenness': edge_betweenness,
            'pagerank': pagerank
        }

    def compute_topological_features(self, features, adj):
        if adj.is_sparse:
            adj_np = adj.to_dense().cpu().detach().numpy()
        else:
            adj_np = adj.cpu().detach().numpy()

        G = nx.from_numpy_array(adj_np)
        n_nodes = adj_np.shape[0]
        if not hasattr(self, 'precomputed_global'):
            print("Precomputing global topological features...")
            self.precomputed_global = self._precompute_global_features(G, k=50)

        edge_indices = adj.nonzero()
        if len(edge_indices) == 0:
            empty = np.empty(0, dtype=int)
            return torch.empty((0, 7)), (empty, empty)

        i_indices = edge_indices[:, 0].cpu().numpy()
        j_indices = edge_indices[:, 1].cpu().numpy()
        n_edges = len(i_indices)
        topological_features = torch.zeros(n_edges, 7)
        # 1. local topological features
        degrees = np.array([G.degree(i) for i in range(n_nodes)])
        adj_matrix = nx.adjacency_matrix(G).astype(bool)
        neighbors_bool = adj_matrix.toarray().astype(bool)
        neighbors_i = neighbors_bool[i_indices]
        neighbors_j = neighbors_bool[j_indices]
        intersection = np.sum(neighbors_i & neighbors_j, axis=1)
        union = np.sum(neighbors_i | neighbors_j, axis=1)
        jaccard_similarities = np.divide(intersection, union,
                                    out=np.zeros_like(intersection, dtype=float),
                                    where=union != 0)
        topological_features[:, 0] = torch.tensor(jaccard_similarities)
        common_neighbors_mask = neighbors_i & neighbors_j
        log_degrees = np.log(np.maximum(degrees, 1.0001))
        inv_log_degrees = 1.0 / log_degrees
        adamic_adar_scores = np.sum(common_neighbors_mask * inv_log_degrees, axis=1)
        topological_features[:, 1] = torch.tensor(adamic_adar_scores)
        degree_sum = degrees[i_indices] + degrees[j_indices]
        topological_features[:, 2] = torch.tensor(degree_sum)

        # 2. global topological features
        betweenness_scores = np.zeros(n_edges)
        edge_betweenness_dict = self.precomputed_global['edge_betweenness']
        for idx in range(n_edges):
            i, j = i_indices[idx], j_indices[idx]
            betweenness_scores[idx] = edge_betweenness_dict.get((i, j),
                                    edge_betweenness_dict.get((j, i), 0))

        topological_features[:, 3] = torch.tensor(betweenness_scores)
        max_degree = degrees.max()
        comm_i = degrees[i_indices] / max_degree
        comm_j = degrees[j_indices] / max_degree
        community_bridge = 1 - np.abs(comm_i - comm_j)
        topological_features[:, 4] = torch.tensor(community_bridge)
        pagerank = np.array([self.precomputed_global['pagerank'][i] for i in range(n_nodes)])
        pagerank_i = pagerank[i_indices]
        pagerank_j = pagerank[j_indices]
        topological_features[:, 5] = torch.tensor(pagerank_i * pagerank_j)
        rw_commute = 1 / np.maximum(pagerank_i * pagerank_j, 1e-8)
        topological_features[:, 6] = torch.tensor(rw_commute)

        return topological_features, (i_indices, j_indices)


    def forward(self, features, adj):
        edge_indices = adj.nonzero()
        if not len(edge_indices):
            return torch.zeros_like(adj), self.node_transform(features)
        i_indices, j_indices = edge_indices.T
        if self.similarity:
            left, right = features[i_indices], features[j_indices]
            stats = torch.stack((F.cosine_similarity(left, right),
                                 (left - right).norm(dim=1)), dim=1)
        else:
            stats, _ = self.compute_topological_features(features, adj)
        scale = stats.std(dim=0, unbiased=len(stats) > 1)
        topological_features = ((stats - stats.mean(dim=0)) / (scale + 1e-8)).to(adj.device)
        h = self.node_transform(features)
        h_i = h[i_indices]
        h_j = h[j_indices]
        # concat features
        edge_features = torch.cat([h_i, h_j, topological_features], dim=1)
        edge_scores = torch.sigmoid(self.edge_scorer(edge_features).squeeze(-1))
        # construct edge weight matrix W
        edge_weight_matrix = torch.sparse_coo_tensor(
            edge_indices.t(),
            edge_scores,
            adj.shape,
            device=adj.device
        ).to_dense()
        return edge_weight_matrix, h


class DualChannelGCN(nn.Module):
    """GPDCF modules with dual-channel GCN"""
    def __init__(self, nfeat, nhid, nclass, dropout, device):
        super().__init__()
        self.device = device
        # shared first layer
        self.gc1_shared = GraphConvolution(nfeat, nhid)
        # separated channels in the second layer
        self.gc2_clean = GraphConvolution(nhid, nclass)
        self.gc2_comp = GraphConvolution(nhid, nclass)
        # residual fusion alpha
        self.alpha_net = nn.Sequential(
            nn.Linear(1, nhid),
            nn.ReLU(),
            nn.Linear(nhid, 1),
            nn.Sigmoid()
        )
        self.dropout = dropout

    def forward(self, features, adj_clean, adj_original, sensitivity_score):
        """
        features: node features
        adj_clean: purified adjacency matrices
        adj_original: original or perturbed adjacency matrix
        sensitivity_score: global sensitivity score
        """
        # shared first layer
        h1 = F.relu(self.gc1_shared(features, adj_original))
        h1 = F.dropout(h1, self.dropout, training=self.training)
        # two channels: purified channel and composed channel
        h_clean = self.gc2_clean(h1, adj_clean)
        h_comp = self.gc2_comp(h1, adj_original)
        # residual fusion
        alpha = self.alpha_net(sensitivity_score.unsqueeze(0).unsqueeze(0))
        output = alpha * h_clean + (1 - alpha) * h_comp
        return F.log_softmax(output, dim=1), alpha


class ATGD:
    """Adaptive Topology-aware Graph Defense (ATGD) framework"""

    def __init__(self, model, args, device, nfeat):
        self.device = device
        self.args = args
        self.best_val_acc = -1
        self.best_val_loss = 10
        self.best_graph = None
        self.weights = None
        self.estimator = None

        from .variants import build_classifier, NoScorer
        variant = getattr(args, 'variant', 'full')
        self.model = build_classifier(args, nfeat, device, DualChannelGCN).to(device)
        self.tsm = (NoScorer() if variant == 'no-tsm' else
                    TopologicalSensitivityModule(nfeat, args.hidden, variant == 'similarity')).to(device)
        self.tsm_cache = {}  # add cache for TSM computations

    def fit(self, features, adj, labels, idx_train, idx_val, **kwargs):
        args = self.args
        # optimizer for GCN
        self.optimizer = optim.Adam(
            list(self.model.parameters()) + list(self.tsm.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        # estimator for adjacency matrix S
        estimator = EnhancedEstimateAdj(adj, self.tsm, symmetric=args.symmetric, device=self.device).to(self.device)
        estimator.gate_c = getattr(args, 'gate_c', .3)
        estimator.edge_mean = getattr(args, 'fusion', 'mlp') == 'edge-mean'
        self.estimator = estimator
        # optimizer for l_recon
        self.optimizer_adj = optim.SGD(
            estimator.parameters(),
            momentum=0.9,
            lr=args.lr_adj
        )
        # optimizer for l1, nuclear norm
        self.optimizer_l1 = PGD(
            estimator.parameters(),
            proxs=[prox_operators.prox_l1],
            lr=args.lr_adj,
            alphas=[args.lambda_1]
        )
        nuclear = (prox_operators.prox_transposed if getattr(args, 'svd', 'legacy') == 'transposed'
                   else prox_operators.prox_nuclear)
        self.optimizer_nuclear = PGD(
            [estimator.estimated_adj],
            proxs=[nuclear],
            lr=args.lr_adj,
            alphas=[args.lambda_2]
        )

        t_total = time.time()
        for epoch in range(args.epochs):
            print('*'*80)
            print(epoch)
            if args.only_gcn:
                self.train_gcn(epoch, features, estimator.estimated_adj, adj, labels, idx_train, idx_val)
            else:
                for i in range(int(args.outer_steps)): #1
                    self.train_adj(epoch, features, adj, labels, idx_train, idx_val)

                for i in range(int(args.inner_steps)):
                    self.train_gcn(epoch, features, estimator.estimated_adj, adj, labels, idx_train, idx_val)


        print("Optimization Finished!")
        print("Total time elapsed: {:.4f}s".format(time.time() - t_total))
        print('*'*80)

        # load best model
        self.model.load_state_dict(self.weights)

    def train_gcn(self, epoch, features, adj_estimated, adj_original, labels, idx_train, idx_val):
        args = self.args
        estimator = self.estimator

        # obtain purified adjacency matrix and sensitivity score
        adj_clean, sensitivity_score = estimator.get_purified_adj(features)
        adj_original_norm = estimator.normalize(adj_original)

        t = time.time()
        self.model.train()
        self.tsm.train()
        self.optimizer.zero_grad()

        # forward of dual-channel GCN
        output, alpha = self.model(features, adj_clean, adj_original_norm, sensitivity_score)
        # L_gnn
        loss_train = F.nll_loss(output[idx_train], labels[idx_train])
        acc_train = accuracy(output[idx_train], labels[idx_train])

        # regularization on alpha
        reg_alpha = args.lambda_alpha * (sensitivity_score - alpha).pow(2)

        total_loss = loss_train + reg_alpha
        total_loss.backward()
        self.optimizer.step()
        print("loss_train: ", loss_train)
        print("total_loss: ", total_loss)

        self.model.eval()
        self.tsm.eval()
        with torch.no_grad():
            output, alpha = self.model(features, adj_clean, adj_original_norm, sensitivity_score)
            loss_val = F.nll_loss(output[idx_val], labels[idx_val])
            acc_val = accuracy(output[idx_val], labels[idx_val])

        # save model
        if acc_val > self.best_val_acc:
            self.best_val_acc = acc_val
            self.best_graph = adj_clean.detach()
            self.weights = deepcopy(self.model.state_dict())
            self.tsm_weights = deepcopy(self.tsm.state_dict())
            #if args.debug:
            print(f'\t=== saving best model, val_acc: {self.best_val_acc.item():.4f}, alpha: {alpha.item():.3f}')

        if args.debug and epoch % 10 == 0:
            print(f'Epoch: {epoch + 1:04d}',
                    f'loss_train: {loss_train.item():.4f}',
                    f'acc_train: {acc_train.item():.4f}',
                    f'loss_val: {loss_val.item():.4f}',
                    f'acc_val: {acc_val.item():.4f}',
                    f'alpha: {alpha.item():.3f}',
                    f'time: {time.time() - t:.4f}s')

    def train_adj(self, epoch, features, adj, labels, idx_train, idx_val):
        """train S with TSM guidance"""

        estimator = self.estimator
        args = self.args
        cache_key = f"epoch_{epoch}"

        print("\n=== train_adj with TSM guidance ===")
        t = time.time()
        estimator.train()
        self.optimizer_adj.zero_grad()

        # Compute edge sensitivity with TSM.
        if cache_key not in self.tsm_cache:
            edge_weights, node_features = self.tsm(features, self.estimator.estimated_adj)
            self.tsm_cache[cache_key] = (edge_weights, node_features)
        else:
            edge_weights, node_features = self.tsm_cache[cache_key]

        # clear cache to save memory
        if len(self.tsm_cache) > 2:
            self.tsm_cache.clear()

        # L_recon
        if getattr(args, 'variant', 'full') == 'no-tsm':
            weight = 1.
        elif getattr(args, 'mapping', 'linear') == 'exp':
            weight = torch.exp(-edge_weights)
        elif getattr(args, 'mapping', 'linear') == 'off':
            weight = 0.
        else:
            weight = getattr(args, 'recon_k', 2.) - edge_weights
        weighted_diff = (estimator.estimated_adj - adj) * weight
        loss_fro = torch.norm(weighted_diff, p='fro')

        # obtain purified adjacency matrix and sensitivity score
        normalized_adj, sensitivity = estimator.get_purified_adj(features)

        # forward of dual-channel GCN
        output, alpha = self.model(features, normalized_adj, estimator.normalize(adj), sensitivity)
        loss_gcn = F.nll_loss(output[idx_train], labels[idx_train])
        acc_train = accuracy(output[idx_train], labels[idx_train])

        # total loss
        loss_differential = loss_fro + loss_gcn
        loss_differential.backward()
        self.optimizer_adj.step()
        print("time_adj_optim_end elapsed: {:.4f}s".format(time.time() - t))

        # proximal steps for l1 and nuclear norm
        if args.lambda_2 != 0:
            self.optimizer_nuclear.zero_grad()
            self.optimizer_nuclear.step()

        self.optimizer_l1.zero_grad()
        self.optimizer_l1.step()

        # to [0,1]
        estimator.estimated_adj.data.copy_(
            torch.clamp(estimator.estimated_adj.data, min=0, max=1)
        )

        self.model.eval()
        normalized_adj, sensitivity = estimator.get_purified_adj(features)
        output, alpha = self.model(features, normalized_adj, estimator.normalize(adj), sensitivity)

        loss_val = F.nll_loss(output[idx_val], labels[idx_val])
        acc_val = accuracy(output[idx_val], labels[idx_val])

        #if args.debug and epoch % 10 == 0:
        print(f'Epoch: {epoch + 1:04d}',
                f'acc_train: {acc_train.item():.4f}',
                f'loss_val: {loss_val.item():.4f}',
                f'acc_val: {acc_val.item():.4f}',
                f'alpha: {alpha.item():.3f}',
                f'sensitivity: {sensitivity.item():.3f}',
                f'time: {time.time() - t:.4f}s')

        # save model
        if acc_val > self.best_val_acc:
            self.best_val_acc = acc_val
            self.best_graph = normalized_adj.detach()
            self.weights = deepcopy(self.model.state_dict())
            self.tsm_weights = deepcopy(self.tsm.state_dict())

    def test(self, features, labels, idx_test):
        print("\t=== testing ATGD ===")
        self.model.eval()
        self.tsm.eval()

        # Use the best purified graph if available
        if self.best_graph is not None:
            adj_clean = self.best_graph
            _, sensitivity = self.estimator.get_purified_adj(features)
        else:
            adj_clean, sensitivity = self.estimator.get_purified_adj(features)

        adj_original = self.estimator.normalize(self.estimator.adj_original)

        with torch.no_grad():
            output, alpha = self.model(features, adj_clean, adj_original, sensitivity)
            loss_test = F.nll_loss(output[idx_test], labels[idx_test])
            acc_test = accuracy(output[idx_test], labels[idx_test])

        print(f"\tTest set results:",
              f"loss= {loss_test.item():.4f}",
              f"accuracy= {acc_test.item():.4f}",
              f"final_alpha= {alpha.item():.3f}")

        return acc_test.item()


class EnhancedEstimateAdj(nn.Module):
    """estimator for S"""
    def __init__(self, adj, tsm_module, symmetric=False, device='cpu'):
        super().__init__()
        n = len(adj)
        self.estimated_adj = nn.Parameter(torch.FloatTensor(n, n))
        self._init_estimation(adj)
        self.symmetric = symmetric
        self.device = device
        self.tsm = tsm_module
        self.adj_original = adj.clone()
        self.gate_c = .3
        self.edge_mean = False

    def _init_estimation(self, adj):
        with torch.no_grad():
            self.estimated_adj.data.copy_(adj)

    def forward(self):
        return self.estimated_adj

    def get_purified_adj(self, features):
        # Compute edge sensitivity with TSM.
        if getattr(self.tsm, 'disabled', False):
            return self.normalize(self.adj_original), self.adj_original.new_tensor(1.)
        edge_weights, node_features = self.tsm(features, self.estimated_adj)
        # global sensitivity score
        sensitivity_score = edge_weights.mean()
        if self.edge_mean:
            mask = self.estimated_adj != 0
            sensitivity_score = edge_weights.sum() / mask.sum().clamp_min(1)
        if self.symmetric:
            adj = (self.estimated_adj + self.estimated_adj.t()) / 2
        else:
            adj = self.estimated_adj
        # soft threshold filtering
        threshold = 0.5 + self.gate_c * sensitivity_score
        purified_adj = adj * (edge_weights > threshold).float()
        #  self-loop and normalization
        purified_adj = purified_adj + torch.eye(adj.shape[0]).to(self.device)
        normalized_adj = self._normalize(purified_adj)

        return normalized_adj, sensitivity_score

    def normalize(self, adj=None):
        if adj is None:
            if self.symmetric:
                adj = (self.estimated_adj + self.estimated_adj.t()) / 2
            else:
                adj = self.estimated_adj

        normalized_adj = self._normalize(adj + torch.eye(adj.shape[0]).to(self.device))
        return normalized_adj

    def _normalize(self, mx):
        rowsum = mx.sum(1)
        r_inv = rowsum.pow(-1 / 2).flatten()
        r_inv[torch.isinf(r_inv)] = 0.
        r_mat_inv = torch.diag(r_inv)
        mx = r_mat_inv @ mx @ r_mat_inv
        return mx
