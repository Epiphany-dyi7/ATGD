"""Export completed experiments to CSV, checking each summary against its seeds."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys


def records(root):
    for path in sorted(root.glob('*/*/config.json')):
        folder = path.parent
        config = json.loads(path.read_text())['cli']
        seeds = config['seeds']
        scores = []
        for seed in seeds:
            run = json.loads((folder / f'seed{seed}' / 'result.json').read_text())
            if run['seed'] != seed or not 0 <= run['test_pct'] <= 100:
                raise ValueError(f'Invalid record for seed {seed} in {folder}')
            scores.append(run['test_pct'])
        mean, std = statistics.mean(scores), statistics.pstdev(scores)
        summary = json.loads((folder / 'summary.json').read_text())
        if (summary['n'] != len(scores) or summary['ddof'] != 0
                or abs(summary['mean_pct'] - mean) > 1e-8
                or abs(summary['std_pct'] - std) > 1e-8):
            raise ValueError(f'Inconsistent summary in {folder}')
        yield [config[key] for key in ('dataset', 'attack', 'budget', 'epochs')] + [
            len(scores), f'{mean:.4f}', f'{std:.4f}']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='output root passed to run.py or grid.py')
    args = parser.parse_args()
    rows = list(records(args.root))
    if not rows:
        parser.error('No condition directories found under the given root')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['dataset', 'attack', 'budget', 'epochs', 'n', 'mean_pct', 'std_pct'])
    writer.writerows(rows)
