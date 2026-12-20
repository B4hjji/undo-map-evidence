"""Exact and simulated sign inference when refresh events are hidden."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import csv
import numpy as np


def log_ratio(total, ends, b, r):
    c = np.arctanh(b*r/(2-r))
    return 2*c*total + (np.arctanh(b)-c)*ends


def path_distribution(h, b, r):
    # Count total positive visits and positive endpoints, retaining final state.
    p = (1+b)/2
    mass = {(0, 0, 0): 1-p, (1, 1, 1): p}
    for _ in range(1, h):
        new = defaultdict(float)
        for (visits, initial, last), prob in mass.items():
            pos = (1-r)*last + r*p
            new[visits+1, initial, 1] += pos*prob
            new[visits, initial, 0] += (1-pos)*prob
        mass = new
    law = np.zeros((h+1, 3))
    for (count, initial, last), prob in mass.items():
        law[count, initial+last] += prob
    return law


def exact(h, b, r, n):
    law = path_distribution(h, b, r)
    all_paths = np.ones((1, 1))
    for _ in range(n):
        full = np.zeros((all_paths.shape[0]+h, all_paths.shape[1]+2))
        for j, k in zip(*law.nonzero()):
            full[j:j+len(all_paths), k:k+all_paths.shape[1]] += law[j, k]*all_paths
        all_paths = full
    optimal = .5*np.minimum(all_paths, all_paths[::-1, ::-1]).sum()
    total = np.arange(h*n+1)*2-h*n
    majority = all_paths[total<0].sum()+.5*all_paths[total==0].sum()
    assert np.isclose(all_paths.sum(), 1)
    return optimal, majority


def verify_likelihood():
    for r in (1/16, .25, .5, 1.):
        for path in product((-1, 1), repeat=8):
            def prob(s):
                p = (1+s*.25*path[0])/2
                for x, y in zip(path, path[1:]):
                    p *= (1-r)*(x == y) + r*(1+s*.25*y)/2
                return p
            ratio = log_ratio(sum(path), path[0]+path[-1], .25, r)
            assert abs(ratio - np.log(prob(1)/prob(-1))) < 1e-12


def project_sign(y):
    # In the basis [constant, alternating action], the empirical design is
    # proportional to [[1,0],[mean(a*y), mean(y)]]. Invert only if nonsingular.
    a = np.tile([-1., 1.], y.shape[2]//2)
    row = y.mean(1)
    x = np.stack([(row*a).mean(-1), row.mean(-1)], axis=-1)
    design = np.zeros((len(row), 2, 2))
    design[:, 0, 0] = 1
    design[:, 1, :] = x
    valid = x[:, 1] != 0
    coefficient = np.zeros(len(row))
    coefficient[valid] = .25*np.linalg.inv(design[valid])[:, 1, 1]
    return coefficient


def risk(score):
    return ((score < -1e-10).sum()+.5*(abs(score) <= 1e-10).sum())/len(score)


def main():
    verify_likelihood()
    rng = np.random.default_rng(33400)
    n, h, b = 8, 16, .25
    with Path('results/dependence.csv').open('w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('kind parameter exact_optimal exact_majority sim_optimal sim_majority sim_projection singular'.split())
        for mode, levels in [('block', (1, 2, 4, 8, 16)), ('refresh', (0, 1/16, .25, .5, 1))]:
            for val in levels:
                block = mode == 'block'
                opt, maj = exact(h//val, b, 1., n) if block else exact(h, b, val, n)
                scores = []
                for _ in range(10):
                    shape = (10000, n)
                    state = np.zeros((*shape, h), dtype=np.int8)
                    for t in range(h):
                        z = 2*(rng.random(shape)<(1+b)/2).astype(np.int8)-1
                        change = (t % val == 0) if block else ((t == 0) | (rng.random(shape)<val))
                        state[..., t] = np.where(change, z, state[..., t-1])
                    total = state.sum((1, 2))
                    ends = (state[..., 0]+state[..., -1]).sum(1)
                    ll = total if block else log_ratio(total, ends, b, val)
                    scores.append(np.stack([ll, total, project_sign(state)]))
                ll, total, coeff = np.concatenate(scores, axis=1)
                out.writerow([mode, val, opt, maj, risk(ll), risk(total), risk(coeff), (coeff == 0).mean()])


if __name__ == '__main__':
    main()
