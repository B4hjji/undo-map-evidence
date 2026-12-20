"""Reward-free angle calibration. Only the evaluator sees target offsets."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from control import evaluate, full_state_return, noise, paths, source_policy, wrap

N = 256
BUDGETS = (1, 2, 4, 8, 16)
CONDITIONS = {
    'white': (.03, 0., 0.),
    'clean': (0., 0., 0.),
    'strong': (.10, 0., 0.),
    'ar90': (.03, .90, 0.),
    'warp': (.03, 0., .25),
}


def features(z, cubic):
    """Every column gains exactly one factor exp(i alpha) under rotation."""
    cols = [z]
    if cubic:
        for k in (1, 2, 3, 4, 5):
            cols.append(z[..., :-2*k]*z[..., 2*k:]*z[..., k:-k].conj())
    return np.concatenate(cols, axis=-1)


def weights(x, ridge=1e-5):
    gram = x.conj().T @ x / len(x)
    return np.linalg.solve(gram + ridge*np.eye(x.shape[1]), x.mean(0).conj())


def relative(z):
    w = z*z[..., :1].conj()
    return torch.tensor(np.concatenate((w.real, w.imag), axis=-1), dtype=torch.float32)


def train_net(z, init=417):
    """Predict the correction relative to frame zero, using only source paths."""
    torch.manual_seed(init)
    net = nn.Sequential(nn.Linear(2*z.shape[-1], 64), nn.SiLU(),
                        nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    x = relative(z)
    y = torch.tensor(np.stack([z[:, 0].real, -z[:, 0].imag], -1), dtype=torch.float32)
    for _ in range(50):
        for idx in torch.randperm(len(z)).split(256):
            loss = (net(x[idx])-y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def fit(actions, seed, init=417):
    rng = np.random.default_rng(seed)
    angle = paths(rng, (8192,), actions)
    z = np.exp(1j*(angle+noise(rng, angle.shape, .03)))
    return (z.mean(0).conj(), weights(z), weights(features(z, True)), train_net(z, init))


def scores(z, fitted):
    mean, linear, cubic, net = fitted
    with torch.no_grad():
        w = net(relative(z)).numpy()
    return {
        'mean': z @ mean,
        'linear': z @ linear,
        'cubic': features(z, True) @ cubic,
        'network': z[..., 0]*(w[..., 0]+1j*w[..., 1]),
    }


def observations(rng, offsets, actions, condition, count):
    sigma, rho, warp = condition
    a = paths(rng, offsets.shape+(count,), actions)
    obs = a + offsets[..., None, None] + warp*np.sin(2*a) + noise(rng, a.shape, sigma, rho)
    return np.exp(1j*obs)


def calibration(out, policy, probe, actions, fitted):
    for label, condition in CONDITIONS.items():
        rng = np.random.default_rng(7130+probe)
        alpha = rng.uniform(-np.pi, np.pi, N)
        z = observations(rng, alpha, actions, condition, max(BUDGETS))
        s = scores(z, fitted)
        for b in BUDGETS:
            estimates = {key: np.angle(v[:, :b].mean(-1)) for key, v in s.items()}
            estimates.update(oracle=alpha, unchanged=np.zeros_like(alpha))
            error = wrap(alpha - np.stack(list(estimates.values())))
            returns = evaluate(policy, error, *condition, seed=8100+probe)
            for name, d, r in zip(estimates, error, returns):
                out.writerows((probe, label, b, j, name, abs(d[j]), r[j]) for j in range(N))


def streams(out, actions, fitted):
    for label in ('drift', 'jump'):
        rng = np.random.default_rng(9500)
        offsets = rng.uniform(-np.pi, np.pi, (N, 6))
        if label == 'drift':
            offsets[:, 1:] = offsets[:, :1]+rng.normal(0, .04, (N, 5)).cumsum(1)
        z = observations(rng, offsets, actions, CONDITIONS['white'], max(BUDGETS))
        evidence = features(z, True) @ fitted[2]
        for b in BUDGETS:
            for name, decay in [('independent', 0), ('pooled', 1), ('forget', .5)]:
                past = 0
                for t in range(6):
                    past = decay*past + evidence[:, t, :b].mean(-1)
                    err = abs(wrap(offsets[:, t]-np.angle(past)))
                    out.writerows((label, b, i, name, t+1, val) for i, val in enumerate(err))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policy = source_policy()
    print('Full-state reference', full_state_return(policy, 11), flush=True)
    with (Path('results/control.csv').open('w', newline='') as f,
          Path('results/streams.csv').open('w', newline='') as g):
        out = csv.writer(f, lineterminator='\n')
        seq = csv.writer(g, lineterminator='\n')
        out.writerow(['probe', 'condition', 'episodes', 'seed', 'method', 'error_rad', 'return'])
        seq.writerow(['condition', 'episodes', 'seed', 'method', 'task', 'error_rad'])
        for probe in range(2):
            actions = np.random.default_rng(35+probe).uniform(-2, 2, 15)
            fitted = fit(actions, 102+probe)
            calibration(out, policy, probe, actions, fitted)
            if probe == 0:
                streams(seq, actions, fitted)
            print('Finished probe', probe, flush=True)


if __name__ == '__main__':
    main()
