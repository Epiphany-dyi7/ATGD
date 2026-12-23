"""Run one condition, with independent models for all requested seeds."""
import argparse
import json
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from atgd.data import load, split_nodes
from atgd.model import ATGD
from atgd.utils import prox_operators


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['toy', 'cora', 'citeseer', 'polblogs'], required=True)
    parser.add_argument('--attack', choices=['clean', 'meta', 'nettack'], default='clean')
    parser.add_argument('--budget', type=int, default=0, help='percent for meta, edges per target for nettack')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(1, 11)))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--data', default='data')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--check', action='store_true', help='prepare and validate inputs only')
    parser.add_argument('--out', default='results')
    parser.add_argument('--variant', choices=['full', 'no-tsm', 'single', 'similarity', 'gat', 'graphsage'], default='full')
    parser.add_argument('--fusion', choices=['mlp', 'equal', 'dense-mean', 'edge-mean'], default='mlp')
    parser.add_argument('--mapping', choices=['linear', 'off', 'exp'], default='linear')
    parser.add_argument('--svd', choices=['legacy', 'transposed'], default='legacy')
    parser.add_argument('--lambda-1', type=float, default=.0005)
    parser.add_argument('--lambda-2', type=float, default=1.5)
    parser.add_argument('--beta', type=float, default=.01)
    parser.add_argument('--recon-k', type=float, default=2.)
    parser.add_argument('--gate-c', type=float, default=.3)
    args = parser.parse_args()
    if args.variant != 'full' and args.fusion != 'mlp':
        parser.error('fusion controls require --variant full')
    if any(not np.isfinite(v) or v < 0 for v in (args.lambda_1, args.lambda_2, args.beta, args.recon_k, args.gate_c)):
        parser.error('all coefficients must be finite and nonnegative')
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error('seeds must be unsigned 32-bit integers')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    allowed = {'clean': [0], 'meta': [5, 10, 15, 20, 25], 'nettack': [1, 2, 3, 4, 5]}
    if args.budget not in allowed[args.attack] or (args.dataset == 'toy' and args.budget):
        parser.error('invalid condition, allowed budgets ' + str(allowed) + ', toy is clean only')
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('use positive epochs and distinct seeds')
    torch.set_num_threads(4)
    budget = args.budget / 100 if args.attack == 'meta' else float(args.budget)
    a, x, y, fixed, hashes, flips = load(args.dataset, args.attack, budget, args.data, args.offline)
    splits = {s: split_nodes(y, s, fixed) for s in args.seeds}
    print(f'nodes={len(y)} edges={a.nnz//2} features={x.shape[1]} flips={flips}', hashes, flush=True)
    if args.check:
        return
    out = Path(args.out) / args.dataset / f'{args.attack}{args.budget}'
    out.mkdir(parents=True, exist_ok=False)
    params = dict(hidden=16, dropout=.5, lr=.01, weight_decay=.0005, lambda_1=args.lambda_1,
                  lambda_2=args.lambda_2, lambda_alpha=args.beta,
                  recon_k=args.recon_k, gate_c=args.gate_c, svd=args.svd,
                  variant=args.variant, mapping=args.mapping, fusion=args.fusion, lr_adj=.01, outer_steps=1, inner_steps=2,
                  symmetric=False, debug=False, only_gcn=False, num_class=int(y.max())+1,
                  epochs=args.epochs, dataset=args.dataset)
    env = {p: version(p) for p in ['numpy', 'torch', 'networkx', 'scipy', 'scikit-learn']}
    env.update(python=platform.python_version(), cuda=torch.version.cuda)
    config = dict(cli=vars(args), params=params, environment=env, sha256=hashes, flips=flips)
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    device = torch.device(args.device)
    features = torch.tensor(x, dtype=torch.float32, device=device)
    adj = torch.tensor(a.toarray(), dtype=torch.float32, device=device)
    labels = torch.tensor(y, dtype=torch.long, device=device)
    scores = []
    for seed, split in splits.items():
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        folder = out / f'seed{seed}'
        folder.mkdir()
        np.savez_compressed(folder / 'split.npz', **split)
        prox_operators.fallback_count = 0
        if device.type == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model = ATGD(None, SimpleNamespace(**params, seed=seed), device, x.shape[1])
        model.fit(features, adj, labels, split['train'], split['val'])
        if device.type == 'cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() if device.type == 'cuda' else None
        score = 100 * model.test(features, labels, split['test'])
        row = dict(seed=seed, test_pct=score, validation_best_pct=100*float(model.best_val_acc),
                   seconds=time.perf_counter()-start, fit_seconds=train_seconds,
                   seconds_per_epoch=train_seconds / args.epochs, peak_cuda_bytes=peak,
                   svd_fallbacks=prox_operators.fallback_count)
        (folder / 'result.json').write_text(json.dumps(row, indent=2, allow_nan=False))
        scores.append(score)
        del model
    summary = dict(n=len(scores), mean_pct=float(np.mean(scores)), std_pct=float(np.std(scores)), ddof=0)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == '__main__':
    main()
