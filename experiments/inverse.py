"""Constrained simulator fit for the physical Pendulum sensor family."""
import csv
from pathlib import Path
import numpy as np
import torch
from control import act, source_policy, start, step, wrap, paths, DT
from risk import precision_model, predict
from transfer import fit

CASES = {'white': (.03, 0., 2), 'moderate': (.06, 0., 2), 'strong': (.10, 0., 2),
         'third': (.03, .15, 3), **{f'warp{c}': (.03, c, 2) for c in (-.2, -.1, .1, .2)}}


def forward(x, actions):
    """Predict angle paths and propagate sensitivities to initial states."""
    alpha, c = x[:, :1], x[:, 1:2]
    k = (x.shape[1]-2)//2
    a, v = x[:, 2:2+k], x[:, 2+k:]
    n = len(x)
    u = np.ones_like(a)
    zero = np.zeros_like(a)
    da, dv = np.stack([u, zero], -1), np.stack([zero, u], -1)
    y = np.empty((n, k, 16))
    jac = np.zeros((n, k, 16, 2+2*k))
    jac[..., 0] = 1
    for t in range(16):
        if t:
            dv = dv + (DT*15*np.cos(a))[..., None]*da
            v = np.clip(v+DT*(15*np.sin(a)+3*actions[t-1]), -8, 8)
            dv *= (abs(v)<8)[..., None]
            da = da+DT*dv
            a = a+DT*v
        y[..., t] = a+alpha+c*np.sin(2*a)
        jac[:, :, t, 1] = np.sin(2*a)
        partial = (1+2*c*np.cos(2*a))[..., None]*da
        for j in range(k):
            jac[:, j, t, 2+j] = partial[:, j, 0]
            jac[:, j, t, 2+k+j] = partial[:, j, 1]
    return y, jac.reshape(n, k*16, 2+2*k)


def solve(y, actions, flexible, *, candidates=2):
    # Start with a coarse direction grid, no privileged initial conditions.
    n, k, frames = y.shape
    if k < 1 or frames != 16 or len(actions) != 15:
        raise ValueError("Need at least one path of 16 readings and 15 actions")
    if not 1 <= candidates <= 12:
        raise ValueError("Choose 1 through 12 starting points")
    width = 2+2*k
    angles = np.linspace(-np.pi, np.pi, 12, endpoint=False)
    a0 = y[:, None, :, 0]-angles[None, :, None]
    v0 = wrap(y[:, :, 2]-y[:, :, 0])[:, None, :]/(2*DT) - 1.5*DT*15*np.sin(a0)
    v0 = np.clip(v0, -1, 1)
    x = np.zeros((n, len(angles), width))
    x[..., 0] = angles
    x[..., 2:2+k], x[..., 2+k:] = a0, v0
    x = x.reshape(-1, width)
    paths_all = np.repeat(y, len(angles), axis=0)
    loss = np.mean(wrap(forward(x, actions)[0]-paths_all)**2, axis=(1, 2))
    chosen = loss.reshape(n, -1).argsort(1)[:, :candidates]
    x = x.reshape(n, -1, width)[np.arange(n)[:, None], chosen].reshape(-1, width)
    obs = np.repeat(y, candidates, axis=0)
    damping = np.full(candidates*n, .01)
    best = np.full(len(x), np.inf)
    saved = x.copy()
    for _ in range(17):
        pred, j = forward(x, actions)
        residual = wrap(obs-pred).reshape(len(x), k*16, 1)
        loss = np.mean(residual**2, axis=(1, 2))
        ok = loss < best
        best[ok] = loss[ok]
        saved[ok] = x[ok]
        damping = np.clip(damping*np.where(ok, .5, 8.), 1e-6, 1e4)
        # Retry rejected updates from the last accepted linearisation.
        if not flexible:
            j[..., 1] = 0.
        jt = j.transpose(0, 2, 1)
        if _ == 0:
            gram = jt@j
            rhs = jt@residual
        else:
            gram[ok] = jt[ok]@j[ok]
            rhs[ok] = jt[ok]@residual[ok]
        reg = np.maximum(np.diagonal(gram, axis1=1, axis2=2), .01)
        delta = np.linalg.solve(gram+np.eye(width)*reg[:, None, :]*damping[:, None, None], rhs)
        x = saved+delta[..., 0]
        x[:, 1] = np.clip(x[:, 1], -.35, .35)
        x[:, 2+k:] = np.clip(x[:, 2+k:], -1., 1.)
    i = candidates*np.arange(n)+best.reshape(n, candidates).argmin(1)
    return saved[i, 0], saved[i, 1]


def invert(measured, c):
    a = measured.copy()
    for _ in range(6):
        a -= (a+c*np.sin(2*a)-measured)/(1+2*c*np.cos(2*a))
    return a


def evaluate(policy, error, c, case, seed):
    rng = np.random.default_rng(seed)
    sd, distortion, k = case
    shape = (error.shape[1], 6)
    a, v = start(rng, shape)
    ret = np.zeros((len(error), *shape))
    for t in range(200):
        raw = a+distortion*np.sin(k*a)+rng.normal(0, sd, shape)+error[..., None]
        obs = invert(raw, c[..., None])
        if not t:
            xa, xv = obs, np.zeros_like(obs)
        else:
            innovation = wrap(obs-xa)
            xa, xv = xa+.55*innovation, xv+.12*innovation/DT
        u = act(policy, xa, xv)
        xa, xv, _ = step(xa, xv, u)
        a, v, reward = step(a, v, u)
        ret += reward
    return ret.mean(2)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policy = source_policy()
    n = 256
    with Path('results/inverse.csv').open('w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('probe condition method trial error fitted_warp sensor_rmse return'.split())
        for p in range(201, 206):
            actions = np.random.default_rng(p).uniform(-2, 2, 15)
            net = fit(actions, 70000+p, 80000+p)[-1]
            model = precision_model(net, actions, 90000+p, 100000+p)
            for label, case in CASES.items():
                sd, c, k = case
                rng = np.random.default_rng(120000+p)
                alpha = rng.uniform(-np.pi, np.pi, n)
                a = paths(rng, (n, 4), actions)
                y = wrap(a+c*np.sin(k*a)+alpha[:, None, None]+rng.normal(0, sd, a.shape))
                x, votes = predict(np.exp(1j*y), net)
                with torch.no_grad():
                    w = model(x).squeeze(-1).clamp(-2, 9).exp().numpy()
                fixed = np.angle((w*np.exp(1j*np.angle(votes))).sum(1))
                estimates = {'network': (fixed, np.zeros(n)), 'rotation': solve(y, actions, False),
                             'joint': solve(y, actions, True)}
                err = wrap(alpha-np.stack([pair[0] for pair in estimates.values()]))
                coeff = np.stack([pair[1] for pair in estimates.values()])
                scores = evaluate(policy, err, coeff, case, 130000+p)
                grid = np.linspace(-np.pi, np.pi, 256, endpoint=False)
                discrepancy = err[..., None]+c*np.sin(k*grid)-coeff[..., None]*np.sin(2*grid)
                rmse = np.sqrt(np.mean(wrap(discrepancy)**2, axis=2))
                for j, name in enumerate(estimates):
                    out.writerows((p, label, name, i, abs(err[j, i]), coeff[j, i],
                                   rmse[j, i], scores[j, i]) for i in range(n))
            print('Finished inverse', p, flush=True)


if __name__ == '__main__':
    main()
