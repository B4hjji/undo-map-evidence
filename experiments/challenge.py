"""Paired comparison requested by the internal reviewer. See docs/referee-plan.md."""
import csv
from pathlib import Path

import numpy as np
import torch

from control import wrap
from inverse import solve
from risk import CAP, TOL, bundles, precision_model, predict, stop, tune
from transfer import CONDITIONS, fit, observations


def compare(p):
    actions = np.random.default_rng(35+p).uniform(-2, 2, 15)
    net = fit(actions, 102+p, 417+p)[-1]
    model = precision_model(net, actions, 42110+100*p, 1111+p)
    threshold = tune(*bundles(actions, net, model, 42111+100*p, 4096))
    rng = np.random.default_rng(910000+p)
    alpha = np.full(4096, .73)
    z = observations(rng, alpha, actions, CONDITIONS['white'], CAP)
    x, votes = predict(z, net)
    with torch.no_grad():
        w = model(x).squeeze(-1).clamp(-2, 9).exp().numpy()
    idx = stop(w.cumsum(1), threshold)
    vote_sum = (np.exp(1j*np.angle(votes))*w).cumsum(1)
    chosen = np.angle(vote_sum[np.arange(len(idx)), idx])
    physical = []
    for k in (1, 2):
        parts = [solve(np.angle(chunk[:, :k]), actions, False)[0]
                 for chunk in np.split(z, 16)]
        physical.append(np.concatenate(parts))
    errors = abs(wrap(np.column_stack([chosen, *physical])-alpha[:, None]))
    if not np.isfinite(errors).all():
        raise ValueError('Nonfinite error')
    return np.column_stack([idx+1, errors])


def summary(rows):
    cost = rows[:, :, 0]
    neural, one, two = (rows[:, :, 1:] > TOL).astype(float).transpose(2, 0, 1)
    mixture = .35*one+.65*two
    groups = [(str(p), a) for p, a in enumerate(rows)]
    groups.append(('all', rows.reshape(-1, 4)))
    for label, data in groups:
        counts = (data[:, 1:] > TOL).sum(0)
        yield [label, len(data), data[:, 0].mean(), *counts,
               (.35*counts[1]+.65*counts[2])/len(data)]
    for metric, d in [('risk', mixture-neural), ('cost', 1.65-cost)]:
        half = 1.96*np.sqrt(d.var(axis=1, ddof=1).sum()/d.shape[1])/len(d)
        print(metric, d.mean(), d.mean()-half, d.mean()+half)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    with Path('results/challenge_trials.csv').open('w', newline='') as f:
        raw = csv.writer(f, lineterminator='\n')
        raw.writerow('probe trial neural_cost neural_error one_error two_error'.split())
        for p in range(5):
            rows.append(compare(p))
            raw.writerows([p, i, int(c), *e] for i, (c, *e) in enumerate(rows[-1]))
            print('Finished probe', p, flush=True)
    with Path('results/challenge.csv').open('w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('probe trials neural_cost neural_fail one_fail two_fail mixture_risk'.split())
        out.writerows(summary(np.stack(rows)))


if __name__ == '__main__':
    main()
