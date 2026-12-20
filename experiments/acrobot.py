"""Two-angle calibration with hidden velocities and Acrobot-v1 book dynamics.

Equations adapted from Gymnasium 1.4.0, see docs/Gymnasium-LICENSE.txt.
"""
import csv
from pathlib import Path
import numpy as np
import torch
from torch import nn

from control import wrap


def flow(s, u):
    a, b, v, w = s
    d = 3.5+np.cos(b)
    c = 1.25+.5*np.cos(b)
    g = 4.9*np.sin(a+b)
    h = -.5*w*(w+2*v)*np.sin(b)+14.7*np.sin(a)+g
    dw = (u + c*h/d - .5*v*v*np.sin(b) - g)/(1.25-c*c/d)
    return np.stack((v, w, -(c*dw+h)/d, dw))


def advance(s, u):
    k1 = flow(s, u)
    k2 = flow(s+.1*k1, u)
    k3 = flow(s+.1*k2, u)
    k4 = flow(s+.2*k3, u)
    out = s+(k1+2*k2+2*k3+k4)/30
    out[:2] = wrap(out[:2])
    out[2] = np.clip(out[2], -4*np.pi, 4*np.pi)
    out[3] = np.clip(out[3], -9*np.pi, 9*np.pi)
    return out


def goal(s):
    return -np.cos(s[0])-np.cos(s[0]+s[1]) > 1.


def controller(s):
    a, b, v, w = s
    return np.where(w-.4*v+.5*np.sin(b)-.4*np.sin(a) >= 0, 1., -1.)


def generate(rng, shape, actions, sd, warp, offset):
    state = rng.uniform(-.1, .1, (4, *shape))
    observed = [state[:2]]
    for u in actions:
        state = advance(state, u)
        assert not goal(state).any()
        observed.append(state[:2])
    angle = np.moveaxis(np.stack(observed, axis=-1), 0, -2)
    return np.exp(1j*(angle+warp*np.sin(2*angle)+offset+rng.normal(0, sd, angle.shape)))


def features(z):
    rel = z*z[..., :1].conj()
    x = np.concatenate([rel.real, rel.imag], -1)
    return torch.tensor(x.reshape(*x.shape[:-2], -1), dtype=torch.float32)


def train(z):
    torch.manual_seed(890)
    model = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                          nn.Linear(64, 4))
    x = features(z)
    y = torch.tensor(np.stack([z[..., 0].real, -z[..., 0].imag], -1).reshape(-1, 4),
                     dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    for _ in range(60):
        for ids in torch.randperm(len(z)).split(256):
            loss = (model(x[ids])-y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def evaluate(errors, sd, warp, seed, velocity_only=False):
    # Errors have shape [policies, starts, 2]. Last row uses full state.
    rng = np.random.default_rng(seed)
    n, m = errors.shape[:2]
    s = np.repeat(rng.uniform(-.1, .1, (4, 1, m)), n+1, axis=1)
    live = np.ones((n+1, m), bool)
    returns = np.zeros((n+1, m))
    for t in range(500):
        a = s[:2, :-1]
        obs = a+warp*np.sin(2*a)+np.moveaxis(errors, -1, 0)+rng.normal(0, sd, (2, 1, m))
        vel = wrap(obs-prev)/.2 if t else np.zeros_like(obs)
        prev = obs
        if velocity_only:
            chosen = np.where(vel[1]-.4*vel[0] >= 0, 1., -1.)
        else:
            chosen = controller([*obs, *vel])
        u = np.vstack([chosen, controller(s[:, -1])])
        s = advance(s, u)
        live &= ~goal(s)
        returns -= live
        if not live.any():
            break
    return returns


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    probe = np.random.default_rng(418).integers(-1, 2, size=15)
    source = generate(np.random.default_rng(419), (8192,), probe, .03, 0., 0.)
    model = train(source)
    n, starts = 1024, 256
    with Path('results/acrobot.csv').open('w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('condition episodes method trial max_error return'.split())
        for label, sd, warp in [('clean', 0., 0.), ('white', .03, 0.), ('warp', .03, .2)]:
            rng = np.random.default_rng(420)
            alpha = rng.uniform(-np.pi, np.pi, (n, 2))
            z = generate(rng, (n, 8), probe, sd, warp, alpha[:, None, :, None])
            with torch.no_grad():
                correction = model(features(z)).numpy().reshape(n, 8, 2, 2)
            votes = {'first': z[..., 0], 'mean': (z*source.mean(0).conj()).sum(-1),
                     'joint': z[..., 0]*(correction[..., 0]+1j*correction[..., 1])}
            for budget in (1, 2, 4, 8):
                estimates = {key: np.angle(v[:, :budget].sum(1)) for key, v in votes.items()}
                estimates.update(unchanged=np.zeros_like(alpha), oracle=alpha)
                residual = wrap(alpha-np.stack(list(estimates.values())))
                returns = evaluate(residual[:, :starts], sd, warp, 421)
                for method, errors, r in zip(estimates, residual, returns):
                    out.writerows((label, budget, method, i, err, r[i] if i < starts else '')
                                  for i, err in enumerate(abs(errors).max(1)))
                out.writerows((label, budget, 'full', i, '', r) for i, r in enumerate(returns[-1]))


if __name__ == '__main__':
    main()
