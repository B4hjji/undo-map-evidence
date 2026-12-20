"""Source-only validation for a particular rotation-invariant stopping rule."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from transfer import CONDITIONS, fit, observations, relative, wrap

CAP = 8
TOL = .1


def upper(errors, n, delta=.05/(CAP+1)):
    """Invert the lower-tail Chernoff inequality for Bernoulli failures."""
    p = errors/n
    if p == 1:
        return 1.
    lo, hi = p, 1.
    for _ in range(50):
        mid = (lo+hi)/2
        kl = (p*np.log(p/mid) if p else 0.) + (1-p)*np.log((1-p)/(1-mid))
        if n*kl > np.log(1/delta):
            hi = mid
        else:
            lo = mid
    return hi


def predict(z, net):
    x = relative(z)
    with torch.no_grad():
        w = net(x).numpy()
    vote = z[..., 0]*(w[..., 0]+1j*w[..., 1])
    return x, vote


def precision_model(net, actions, seed=42110, init=1111):
    rng = np.random.default_rng(seed)
    z = observations(rng, np.zeros(4096), actions, CONDITIONS['white'], CAP)
    x, vote = predict(z.reshape(-1, 16), net)
    # Conditional squared chord distance is rotation invariant.
    loss = torch.tensor(2-2*np.cos(np.angle(vote)), dtype=torch.float32)
    torch.manual_seed(init)
    model = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64),
                          nn.SiLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    for _ in range(50):
        for idx in torch.randperm(len(x)).split(512):
            logw = model(x[idx]).squeeze(-1).clamp(-2, 9)
            obj = (logw.exp()*loss[idx]-logw).mean()
            opt.zero_grad()
            obj.backward()
            opt.step()
    return model.eval()


def bundles(actions, net, model, seed, n, target=None):
    rng = np.random.default_rng(seed)
    alpha = rng.uniform(-np.pi, np.pi, n) if target else np.zeros(n)
    z = observations(rng, alpha, actions, CONDITIONS[target or 'white'], CAP)
    x, votes = predict(z, net)
    with torch.no_grad():
        w = model(x).squeeze(-1).clamp(-2, 9).exp().numpy()
    estimate = np.angle((np.exp(1j*np.angle(votes))*w).cumsum(1))
    return w.cumsum(1), abs(wrap(estimate-alpha[:, None]))


def stop(precision, threshold):
    return np.minimum((precision < threshold).sum(1), precision.shape[1]-1)


def selected(err, indices):
    return err[np.arange(len(err)), indices]


def tune(precision, err):
    for threshold in np.geomspace(1., 100000., 240):
        if (selected(err, stop(precision, threshold)) > TOL).mean() <= .035:
            return threshold
    raise ValueError('No feasible stopping threshold on tuning split')


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actions = np.random.default_rng(35).uniform(-2, 2, 15)
    net = fit(actions, 102)[-1]
    model = precision_model(net, actions)
    threshold = tune(*bundles(actions, net, model, 42111, 4096))
    with (Path('results/risk.csv').open('w', newline='') as summary,
          Path('results/risk_trials.csv').open('w', newline='') as trials):
        out = csv.writer(summary, lineterminator='\n')
        raw = csv.writer(trials, lineterminator='\n')
        out.writerow(['condition', 'rule', 'threshold', 'n', 'mean_episodes', 'failures',
                      'failure_rate', 'source_upper', 'mae'])
        raw.writerow(['condition', 'seed', 'adaptive_episodes'] +
                     [f'error_{k+1}' for k in range(CAP)])
        for label in ['validation', *CONDITIONS]:
            if label == 'validation':
                precision, err = bundles(actions, net, model, 42112, 8192)
            else:
                precision, err = bundles(actions, net, model, 42113, 4096, label)
            n = len(err)
            idx = stop(precision, threshold)
            raw.writerows([label, i, idx[i]+1, *row] for i, row in enumerate(err))
            for b in range(CAP+1):
                use = idx if b == 0 else np.full(n, b-1)
                errors = selected(err, use)
                bad = (errors > TOL).sum()
                bound = upper(bad, n) if label == 'validation' else ''
                out.writerow([label, b or 'adaptive', threshold, n, use.mean()+1,
                              bad, bad/n, bound, errors.mean()])


if __name__ == '__main__':
    main()
