"""Five held-out Pendulum probes, a source-only shift detector and causal observer."""
import csv
from pathlib import Path
import numpy as np
import torch
from torch import nn

from control import DT, start, step, act, source_policy, noise, wrap
from transfer import fit, observations, CONDITIONS
from risk import bundles, precision_model, predict, tune, stop, TOL

TEST = {**CONDITIONS, **{f'sd{x}': (x, 0., 0.) for x in (.04, .06, .08)},
        **{f'warp{x}': (.03, 0., x) for x in (-.2, -.1, .1, .2)}}
TRAIN = ['white', 'ar90', 'clean', 'strong', 'warp', 'negative']


def relative_features(z):
    delta = np.angle(z[..., 1:]*z[..., :-1].conj())
    acc = np.diff(delta, axis=-1)
    return np.concatenate([delta, acc, abs(acc)], axis=-1)


def detector(actions, seed):
    rng = np.random.default_rng(20000+seed)
    x = []
    for label in TRAIN:
        env = (.03, 0., -.25) if label == 'negative' else CONDITIONS[label]
        obs = observations(rng, np.zeros(512), actions, env, 4)
        x.append(relative_features(obs).reshape(2048, -1))
    x = torch.tensor(np.concatenate(x), dtype=torch.float32)
    y = torch.arange(len(x)) >= len(x)//2
    mean, scale = x.mean(0), x.std(0).clamp_min(.0001)
    x = (x-mean)/scale
    torch.manual_seed(21000+seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 32),
                        nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    for _ in range(22):
        for idx in torch.randperm(len(x)).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx])[:, 0], y[idx].float())
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def score(z):
        a = torch.tensor(relative_features(z[:, :4]), dtype=torch.float32)
        return net((a-mean)/scale).mean(1).squeeze(-1).numpy()

    validation = observations(rng, np.zeros(2048), actions, CONDITIONS['white'], 4)
    return score, np.quantile(score(validation), .90)


def paired_return(policy, residual, params, seed):
    """Compare differencing and a fixed-gain observer with known source physics."""
    rng = np.random.default_rng(seed)
    sigma, rho, warp = params
    shape = (len(residual), 6)
    a, v = start(rng, shape)
    err = noise(rng, shape+(200,), sigma, rho)
    total = np.zeros((2, *shape))
    for t in range(200):
        y = a + warp*np.sin(2*a) + err[..., t] + residual[:, None]
        if not t:
            y = np.stack([y, y])
            xa, xv = y[1], np.zeros(shape)
            diff = np.zeros(shape)
        else:
            diff = wrap(y[0]-prev)/DT
            innovation = wrap(y[1]-xa)
            xa, xv = xa+.55*innovation, xv+.12*innovation/DT
        u = np.stack([act(policy, y[0], diff), act(policy, xa, xv)])
        prev = y[0]
        xa, xv, _ = step(xa, xv, u[1])
        a, v, reward = step(a, v, u)
        total += reward
    return total.mean(-1)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policy = source_policy()
    n = 1024
    with (Path('results/sensor_trials.csv').open('w', newline='') as raw,
          Path('results/filter_trials.csv').open('w', newline='') as ret):
        r = csv.writer(raw, lineterminator='\n')
        f = csv.writer(ret, lineterminator='\n')
        r.writerow('probe condition trial adaptive_cost adaptive_error fixed4_error score cutoff'.split())
        f.writerow('probe condition trial error difference observer'.split())
        for p in range(100, 105):
            actions = np.random.default_rng(p).uniform(-2, 2, 15)
            net = fit(actions, 70000+p, 80000+p)[-1]
            model = precision_model(net, actions, 90000+p, 100000+p)
            threshold = tune(*bundles(actions, net, model, 110000+p, 4096))
            score, cutoff = detector(actions, p)
            for label, env in TEST.items():
                rng = np.random.default_rng(120000+p)
                alpha = rng.uniform(-np.pi, np.pi, n)
                z = observations(rng, alpha, actions, env, 8)
                x, votes = predict(z, net)
                with torch.no_grad():
                    w = model(x).squeeze(-1).clamp(-2, 9).exp().numpy()
                idx = stop(w.cumsum(1), threshold)
                signed = wrap(alpha[:, None]-np.angle((w*np.exp(1j*np.angle(votes))).cumsum(1)))
                chosen = signed[np.arange(n), idx]
                scores = score(z)
                r.writerows((p, label, i, idx[i]+1, abs(chosen[i]), abs(signed[i, 3]),
                             scores[i], cutoff) for i in range(n))
                if label in ('white', 'strong', 'warp'):
                    a, b = paired_return(policy, chosen[:256], env, 130000+p)
                    f.writerows((p, label, i, abs(chosen[i]), a[i], b[i]) for i in range(256))
            print('Completed', p, flush=True)


if __name__ == '__main__':
    main()
