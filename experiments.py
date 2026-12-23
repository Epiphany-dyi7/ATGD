"""Preview, execute or summarize controlled ATGD comparisons."""
import argparse
import csv
import itertools
from pathlib import Path
import subprocess
import sys

from summarize import records

SWEEPS = {
    'lambda-1': [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3],
    'lambda-2': [0, .5, 1, 1.5, 2],
    'beta': [0, .001, .01, .1, 1],
    'recon-k': [0, 1, 2, 3, 4, 5],
    'gate-c': [0, .1, .2, .3, .4, .5],
}


def cases(study):
    if study == 'fig3':
        for variant, dataset, budget in itertools.product(
                ('full', 'no-tsm', 'single', 'similarity'),
                ('cora', 'citeseer', 'polblogs'), range(0, 26, 5)):
            yield variant, dataset, 'meta' if budget else 'clean', budget, ['--variant', variant]
    if study == 'fig5':
        for param, values in SWEEPS.items():
            for value, (attack, budget) in itertools.product(values, [('meta', 25), ('nettack', 5)]):
                yield f'{param}_{value}', 'cora', attack, budget, ['--'+param, str(value)]
    if study == 'table10':
        for variant, dataset, budget in itertools.product(
                ('full', 'gat', 'graphsage'), ('cora', 'polblogs'), (0, 5, 10)):
            yield variant, dataset, 'meta' if budget else 'clean', budget, ['--variant', variant]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=['fig3', 'fig5', 'table10'])
    parser.add_argument('--dataset', choices=['cora', 'citeseer', 'polblogs'])
    parser.add_argument('--budget', type=int)
    parser.add_argument('--case', help='exact name from preview, e.g. no-tsm or beta_0.01')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(1, 11)))
    parser.add_argument('--out', type=Path, default=Path('results/studies'))
    parser.add_argument('--offline', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--train', action='store_true')
    mode.add_argument('--csv', action='store_true')
    args = parser.parse_args()
    plan = [(tag, d, a, b, flags) for tag, d, a, b, flags in cases(args.study)
            if args.dataset in (None, d) and args.budget in (None, b) and args.case in (None, tag)]
    if not plan:
        parser.error('No matching conditions. Preview the unfiltered study.')
    root = args.out / args.study
    if args.csv:
        rows = []
        for tag in sorted({x[0] for x in plan}):
            wanted = {(d, a, b) for t, d, a, b, _ in plan if t == tag}
            rows.extend([[tag, *row] for row in records(root / tag) if tuple(row[:3]) in wanted])
        if not rows:
            parser.error('No results found for this selection')
        writer = csv.writer(sys.stdout, lineterminator='\n')
        writer.writerow(['case','dataset','attack','budget','epochs','n','mean_pct','std_pct'])
        writer.writerows(rows)
        print(f'Exported {len(rows)} of {len(plan)} conditions', file=sys.stderr)
        return
    for tag, d, a, b, flags in plan:
        cmd = ['run.py', '--dataset', d, '--attack', a, '--budget', str(b), *flags,
               '--epochs', str(args.epochs), '--seeds', *map(str, args.seeds), '--out', str(root / tag)]
        if args.offline:
            cmd.append('--offline')
        print(tag, d, a, b, flush=True)
        if args.train:
            subprocess.run([sys.executable, *cmd], check=True)
    print(f'{len(plan)} conditions, {len(plan)*len(args.seeds)} model fits')


if __name__ == '__main__':
    main()
