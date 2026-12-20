"""Reconstruct the paired return intervals and counts added after review."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


def return_intervals():
    with Path('results/returns.csv').open() as f:
        rows = sorted(csv.DictReader(f), key=lambda row: (int(row['probe']), int(row['seed'])))
    assert [(int(row['probe']), int(row['seed'])) for row in rows] == [
        (p, i) for p in range(5) for i in range(1024)]
    a = np.array([[float(row[m]) for m in ('adaptive', 'fixed2', 'fixed3')]
                  for row in rows]).reshape(5, 1024, 3)
    rng = np.random.default_rng(73160)
    draws = np.zeros((5000, 2))
    for group in a:
        d = group[:, :1]-group[:, 1:]
        for chunk in np.split(draws, 50):
            indices = rng.integers(len(group), size=(len(chunk), len(group)))
            chunk += d[indices].mean(1)/len(a)
    for j in range(2):
        delta = a[:, :, 0]-a[:, :, j+1]
        yield ['adaptive_minus_fixed'+str(j+2), delta.size, delta.mean(),
               *np.quantile(draws[:, j], [.025, .975])]


def discordant_counts():
    cases = defaultdict(lambda: defaultdict(dict))
    with Path('results/inverse.csv').open() as f:
        for row in csv.DictReader(f):
            if row['method'] in ('joint', 'rotation'):
                pair = cases[row['condition']][row['probe'], row['trial']]
                assert row['method'] not in pair
                pair[row['method']] = float(row['error']) > .1
    for name, pairs in sorted(cases.items()):
        assert len(pairs) == 1280
        joint, rotation = np.array([[p['joint'], p['rotation']] for p in pairs.values()]).T
        yield [name, len(pairs), (joint & ~rotation).sum(), (rotation & ~joint).sum(),
               (joint & rotation).sum(), (~joint & ~rotation).sum()]


if __name__ == '__main__':
    for file, header, rows in [
        ('return_intervals', 'contrast bundles difference lower upper', return_intervals()),
        ('warp_pairs', 'condition bundles joint_only rotation_only both neither', discordant_counts())
    ]:
        with Path('results', file+'.csv').open('w', newline='') as f:
            out = csv.writer(f, lineterminator='\n')
            out.writerow(header.split())
            out.writerows(rows)
