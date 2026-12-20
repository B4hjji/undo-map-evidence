"""Exact sign testing in the reward-free two-action family."""
import csv
import math
from pathlib import Path

import numpy as np


def risk(draws, bias):
    """Fair tie break. Work in log space to include long horizons."""
    p = (1 + bias) / 2
    total = 0.0
    for j in range(draws // 2 + 1):
        logp = (math.lgamma(draws + 1) - math.lgamma(j + 1)
                - math.lgamma(draws - j + 1) + j * math.log(p)
                + (draws - j) * math.log1p(-p))
        total += math.exp(logp) * (0.5 if 2 * j == draws else 1)
    return total


def experiment():
    rng = np.random.default_rng(129)
    with Path('results/binary.csv').open('w', newline='') as file:
        out = csv.writer(file, lineterminator='\n')
        out.writerow(['bias', 'episodes', 'horizon', 'blocks', 'lambda_min',
                      'draws', 'exact_error', 'sim_error', 'expected_loss'])
        for b in (0.125, 0.25, 0.5):
            for h in [2**i for i in range(1, 8)]:
                for k in sorted({1, h, max(h // 4, 1)}):
                    m = 8 * k
                    err = risk(m, b)
                    count = rng.binomial(m, (1+b)/2, size=100_000)
                    wrong = (2*count < m) | ((2*count == m) & (rng.random(len(count)) < .5))
                    out.writerow([b, 8, h, k, b*b/2, m, err, wrong.mean(), h * err])


if __name__ == '__main__':
    experiment()
