"""Measure input-edge statistics for the representative Table VIII settings."""
import csv
from runtime import BASE, ROOT, load_data, train
from atgd.data import load


def main():
    out = ROOT / 'diagnostics'
    out.mkdir(exist_ok=False)
    rows = []
    for dataset in ('cora', 'polblogs'):
        d = load_data(dataset, 10)
        for budget in (5, 15, 25):
            a, _, _, _, _, _ = load(dataset, 'meta', budget / 100, BASE / 'data', True)
            record = train(d, a, dataset, 10, out / dataset / str(budget), epochs=20)
            retained = 100 * record['native_bestgraph_retention_input']
            rows.append(dict(dataset=dataset, budget=budget, seed=10,
                             mean_input=record['W_observed_edge_mean'], alpha=record['alpha'],
                             pruned_pct=100-retained, retained_pct=retained,
                             final_gate_pct=100*record["current_gate_retention_input"], test_pct=record['test_acc']))
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
