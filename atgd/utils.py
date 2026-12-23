"""Graph convolution and proximal operators used by ATGD."""
import math
import warnings

import torch
from torch.nn.modules.module import Module
from torch.nn.parameter import Parameter
from torch.optim import Optimizer
from torch.optim.optimizer import required


class GraphConvolution(Module):
    """Simple GCN layer, similar to https://github.com/tkipf/pygcn
    """
    def __init__(self, in_features, out_features, with_bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if with_bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        """ Graph Convolutional Layer forward function
        """
        if input.data.is_sparse:
            support = torch.spmm(input, self.weight)
        else:
            support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class PGD(Optimizer):
    """Proximal gradient descent.

    Parameters
    ----------
    params : iterable
        iterable of parameters to optimize or dicts defining parameter groups
    proxs : iterable
        iterable of proximal operators
    alpha : iterable
        iterable of coefficients for proximal gradient descent
    lr : float
        learning rate
    momentum : float
        momentum factor (default: 0)
    weight_decay : float
        weight decay (L2 penalty) (default: 0)
    dampening : float
        dampening for momentum (default: 0)

    """

    def __init__(self, params, proxs, alphas, lr=required, momentum=0, dampening=0, weight_decay=0):
        defaults = dict(lr=lr, momentum=0, dampening=0,
                        weight_decay=0, nesterov=False)


        super(PGD, self).__init__(params, defaults)

        for group in self.param_groups:
            group.setdefault('proxs', proxs)
            group.setdefault('alphas', alphas)

    def step(self, delta=0, closure=None):
        for group in self.param_groups:
            lr = group['lr']
            proxs = group['proxs']
            alphas = group['alphas']

            # apply the proximal operator to each parameter in a group
            for param in group['params']:
                for prox_operator, alpha in zip(proxs, alphas):
                    param.data = prox_operator(param.data, alpha=alpha*lr)


class ProxOperators():
    def __init__(self):
        self.nuclear_norm = None
        self.fallback_count = 0

    def prox_l1(self, data, alpha):
        """proximal operator for L1 norm"""
        data = torch.mul(torch.sign(data), torch.clamp(torch.abs(data)-alpha, min=0))
        return data

    def prox_nuclear(self, data, alpha):
        """proximal operator for nuclear norm -- using truncated SVD for acceleration"""
        if data.dim() < 2:
            return data

        if data.dim() > 2:
            return data

        device = data.device

        # Use the original low-rank update for large matrices.
        if data.shape[0] > 500 or data.shape[1] > 500:
            return self.prox_nuclear_truncated_fast(data, alpha)
        else:
            # full SVD with smaller matrix
            U, S, Vh = torch.linalg.svd(data, full_matrices=False)
            self.nuclear_norm = S.sum()
            S = torch.clamp(S - alpha, min=0)

            if len(S) > 0:
                diag_S = torch.diag(S)
                return torch.matmul(torch.matmul(U, diag_S), Vh)
            else:
                return torch.zeros_like(data)

    def prox_transposed(self, data, alpha):
        """Optional rank-100 update with V transposed and the original support mask."""
        if max(data.shape) <= 500:
            return self.prox_nuclear(data, alpha)
        u, s, v = torch.svd_lowrank(data, q=min(100, min(data.shape)-1), niter=2)
        self.nuclear_norm = s.sum().item()
        result = (u * (s - alpha).clamp_min(0)) @ v.T
        return torch.where(data.abs() > 1e-8, result, data * .1)

    def prox_nuclear_truncated_fast(self, data, alpha, k=100):
        """fast truncated svd for large matrix"""
        device = data.device
        m, n = data.shape
        k = min(k, min(m, n) - 1)

        try:
            # USE randomized SVD
            U, S, Vh = torch.svd_lowrank(data, q=k, niter=2)

            self.nuclear_norm = S.sum().item()

            S = torch.clamp(S - alpha, min=0)

            # reconstruct
            if (S > 0).sum() > 0:
                k_eff = (S > 0).sum()
                S = S[:k_eff]
                U = U[:, :k_eff]
                Vh = Vh[:k_eff, :]

                result = torch.einsum('ij,j,jk->ik', U, S, Vh)

                mask = (data.abs() > 1e-8).float()
                result = result * mask + data * (1 - mask) * 0.1

                return result
            else:
                return torch.zeros_like(data)

        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError as e:
            self.fallback_count += 1
            if self.fallback_count == 1:
                warnings.warn(f"Legacy SVD fallback to Frobenius shrinkage ({e})", RuntimeWarning)
            return data * torch.clamp(1 - alpha / (torch.norm(data, 'fro') + 1e-8), min=0)

prox_operators = ProxOperators()
