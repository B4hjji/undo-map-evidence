"""Fresh equal-cost test across five fitted models and action schedules."""
import csv
from pathlib import Path

import numpy as np
import torch

from control import evaluate, source_policy, wrap
from risk import CAP, TOL, bundles, precision_model, predict, stop, tune, upper
from transfer import CONDITIONS, fit, observations

DELTA = .05/50


def floor_at(cost, losses):
    """An LP with sum and cost constraints has a vertex on at most two budgets."""
    best = min(x for i, x in enumerate(losses, 1) if i <= cost)
    for i, x in enumerate(losses, 1):
        for j, y in enumerate(losses, 1):
            if i < cost < j:
                best = min(best, ((j-cost)*x+(cost-i)*y)/(j-i))
    return best


def bounds(err, idx):
    n = len(idx)
    lower = [1-upper((col <= TOL).sum(), n, DELTA) for col in err.T]
    adaptive = (abs(err[np.arange(n), idx]) > TOL).sum()
    risk_bound = upper(adaptive, n, DELTA)
    cost = 1+idx.mean()
    cost_bound = min(CAP, cost+(CAP-1)*np.sqrt(np.log(1/DELTA)/(2*n)))
    return [cost, cost_bound, adaptive/n, risk_bound, floor_at(cost_bound, lower), *lower]


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policy = source_policy()
    with (Path('results/replication.csv').open('w', newline='') as f,
          Path('results/returns.csv').open('w', newline='') as g):
        out = csv.writer(f, lineterminator='\n')
        raw = csv.writer(g, lineterminator='\n')
        out.writerow(['probe', 'threshold', 'cost', 'cost_upper', 'risk', 'risk_upper',
                      'mixture_lower', *[f'lower_{b}' for b in range(1, CAP+1)],
                      *[f'fail_{b}' for b in range(1, CAP+1)], 'adaptive_fail', 'episodes_total'])
        raw.writerow(['probe', 'seed', 'adaptive', 'fixed2', 'fixed3', 'oracle'])
        for p in range(5):
            actions = np.random.default_rng(35+p).uniform(-2, 2, 15)
            net = fit(actions, 102+p, 417+p)[-1]
            model = precision_model(net, actions, 42110+100*p, 1111+p)
            threshold = tune(*bundles(actions, net, model, 42111+100*p, 4096))
            rng = np.random.default_rng(55070+p)
            alpha = np.full(16384, .73)
            z = observations(rng, alpha, actions, CONDITIONS['white'], CAP)
            x, votes = predict(z, net)
            with torch.no_grad():
                w = model(x).squeeze(-1).clamp(-2, 9).exp().numpy()
            idx = stop(w.cumsum(1), threshold)
            estimates = np.angle((np.exp(1j*np.angle(votes))*w).cumsum(1))
            signed = wrap(alpha[:, None]-estimates)
            chosen = signed[np.arange(len(idx)), idx]
            errors = abs(signed)
            stats = bounds(errors, idx)
            out.writerow([p, threshold, *stats, *(errors > TOL).sum(0),
                          (abs(chosen) > TOL).sum(), (idx+1).sum()])
            residual = np.stack([chosen, signed[:, 1], signed[:, 2], np.zeros_like(chosen)])
            values = evaluate(policy, residual[:, :1024], *CONDITIONS['white'], seed=61000+p)
            raw.writerows([p, j, *row] for j, row in enumerate(values.T))
            print(p, stats[:5], values.mean(1), flush=True)


if __name__ == '__main__':
    main()
