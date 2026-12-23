"""Run the public three-dataset grid or validate all inputs."""
import argparse
from pathlib import Path
import subprocess
import sys

from atgd.data import load, split_nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', help='run 330 fits, otherwise only check data')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--data', default='data')
    parser.add_argument('--out', default='results/grid')
    args = parser.parse_args()
    conditions = [('clean', 0)] + [('meta', i*5) for i in range(1, 6)]
    conditions += [('nettack', i) for i in range(1, 6)]
    for name in ('cora', 'citeseer', 'polblogs'):
        for attack, budget in conditions:
            b = budget / 100 if attack == 'meta' else float(budget)
            a, _, y, fixed, _, flips = load(name, attack, b, args.data, args.offline)
            for seed in range(1, 11):
                split_nodes(y, seed, fixed)
            print(name, attack, budget, len(y), a.nnz // 2, flips, flush=True)
            if args.train:
                subprocess.run([sys.executable, str(Path(__file__).with_name('run.py')),
                                '--dataset', name, '--attack', attack, '--budget', str(budget),
                                '--data', args.data, '--out', args.out, '--offline'], check=True)


if __name__ == '__main__':
    main()
