"""Prefix confidence sets calibrated on independent simulated bundles."""
import csv
from pathlib import Path

import numpy as np
import torch

from transfer import BUDGETS, CONDITIONS, fit, observations, relative, wrap

B = np.array(BUDGETS)
TOL = .10
COVERAGE = .95


def sample(fit_net, actions, seed, size, environment, target):
    rng = np.random.default_rng(seed)
    alpha = rng.uniform(-np.pi, np.pi, size) if target else np.zeros(size)
    z = observations(rng, alpha, actions, environment, B[-1])
    with torch.no_grad():
        pair = fit_net(relative(z)).numpy()
    return z[..., 0]*(pair[..., 0]+1j*pair[..., 1]), alpha


def table(x, y, bins=16):
    cuts = np.quantile(x, np.arange(1, bins)/bins)
    group = np.searchsorted(cuts, x)
    values = [np.sqrt(np.mean(y[group == i]**2)) for i in range(bins)]
    return cuts, np.maximum(values, .001)


def lookup(x, model):
    cuts, values = model
    return values[np.searchsorted(cuts, x)]


def combine(s, weighting):
    if weighting is None:
        weighted = s
    else:
        weighted = s/lookup(abs(s), weighting)**2
    return weighted.cumsum(1)[:, B-1]/B


def scale(pred, models):
    return np.column_stack([lookup(abs(x), model) for x, model in zip(pred.T, models)])


def quantile(x):
    rank = int(np.ceil((len(x)+1)*COVERAGE))
    return np.sort(x, axis=0)[rank-1]


def decide(radii):
    ok = radii <= TOL
    deploy = ok.any(1)
    t = np.where(deploy, ok.argmax(1), len(B)-1)
    return t, deploy


def experiment():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actions = np.random.default_rng(35).uniform(-2, 2, 15)
    net = fit(actions, 102)[-1]
    pilot, _ = sample(net, actions, 30101, 4096, CONDITIONS['white'], False)
    cal, _ = sample(net, actions, 30102, 4096, CONDITIONS['white'], False)
    with (Path('results/stopping.csv').open('w', newline='') as f,
          Path('results/radii.csv').open('w', newline='') as g):
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['method', 'condition', 'seed', 'episodes', 'deploy', 'error_rad',
                      'radius', 'simultaneous', 'fixed_error_rad'])
        fixed = csv.writer(g, lineterminator='\n')
        fixed.writerow(['method', 'episodes', 'fixed_radius', 'max_score_quantile'])
        for name, w in [('plain', None), ('weighted', table(abs(pilot), np.angle(pilot)))]:
            models = [table(abs(x), np.angle(x)) for x in combine(pilot, w).T]
            cp = combine(cal, w)
            err = abs(np.angle(cp))
            q = quantile((err/scale(cp, models)).max(1))
            fixed_q = quantile(err)
            for b, v in zip(B, fixed_q):
                fixed.writerow([name, b, v, q])
            # Select the first valid fixed budget from source data only.
            valid = np.flatnonzero(fixed_q <= TOL)
            base = valid[0] if len(valid) else -1
            for cond, params in CONDITIONS.items():
                target, alpha = sample(net, actions, 30103, 2048, params, True)
                pred = combine(target, w)
                radii = np.minimum(np.pi, q*scale(pred, models))
                t, deploy = decide(radii)
                errors = abs(wrap(np.angle(pred)-alpha[:, None]))
                joint = (errors <= radii).all(1)
                for i, j in enumerate(t):
                    out.writerow([name, cond, i, B[j], int(deploy[i]), errors[i, j],
                                  radii[i, j], int(joint[i]), errors[i, base]])


if __name__ == '__main__':
    experiment()
