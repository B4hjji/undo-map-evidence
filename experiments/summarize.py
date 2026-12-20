"""Regenerate descriptive tables, paired intervals and figures from saved trials."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('results')
BLUE, RED, TEAL, GREY = '#28559c', '#bb4624', '#00776d', '#546174'


def rows(file):
    with (ROOT / f'{file}.csv').open() as data:
        yield from csv.DictReader(data)


def write(file, cols, data):
    with (ROOT / f'{file}.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(cols.split())
        writer.writerows(data)


def summarize():
    ctrl = defaultdict(dict)
    for x in rows('control'):
        key = int(x['probe']), x['condition'], int(x['episodes']), x['method']
        ctrl[key][int(x['seed'])] = (float(x['error_rad']), float(x['return']))
    assert all(set(v) == set(range(256)) for v in ctrl.values())
    arrays = {k: np.array([v[i] for i in range(256)]) for k, v in ctrl.items()}
    means = {k: v.mean(0) for k, v in arrays.items()}
    write('means', 'probe condition episodes method mae mean_return',
          ((*k, *v) for k, v in means.items()))
    draws = np.random.default_rng(2001).integers(256, size=(5000, 256))
    comparisons = []
    for key in means:
        *task, method = key
        if method not in ('cubic', 'network'):
            continue
        for other in ('linear', 'mean', 'cubic'):
            if method == other:
                continue
            delta = arrays[key]-arrays[(*task, other)]
            boot = delta[draws].mean(1)
            for i, unit in enumerate(('rad', 'return')):
                comparisons.append([*key, other, unit, delta[:, i].mean(),
                                    *np.quantile(boot[:, i], [.025, .975])])
    write('paired', 'probe condition episodes method vs metric difference low high', comparisons)
    seq = defaultdict(lambda: np.zeros(256))
    for x in rows('streams'):
        if int(x['task']) > 1:
            k = x['condition'], int(x['episodes']), x['method']
            seq[k][int(x['seed'])] += float(x['error_rad'])/5
    write('sequential', 'condition episodes method mae low high',
          ((*k, v.mean(), *np.quantile(v[draws].mean(1), [.025, .975])) for k, v in seq.items()))
    adaptive = defaultdict(list)
    for x in rows('stopping'):
        adaptive[x['method'], x['condition']].append(
            [int(x['episodes']), int(x['deploy']), int(x['simultaneous']),
             int(x['deploy']) and float(x['error_rad']) > .1, float(x['fixed_error_rad']) > .1])
    write('coverage', 'method condition cost deploy simultaneous fail_and_deploy fixed_fail',
          ((*k, *np.mean(v, axis=0)) for k, v in adaptive.items()))
    return means, seq


def plot(means, seq):
    plt.rcParams.update({'font.size': 10, 'text.color': '#18283f',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#a4acb9',
                         'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                         'axes.titlepad': 12, 'legend.frameon': False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout='constrained')
    ax, bx, cx, dx = axes.flat
    for a in axes.flat:
        a.grid(axis='y', color='#e2e6ed')
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=5)
    data = [x for x in rows('binary') if float(x['bias']) == .25]
    for name, color in [('One draw per episode', RED), ('One draw per frame', BLUE)]:
        sub = [x for x in data if x['blocks'] == ('1' if color == RED else x['horizon'])]
        ax.plot([int(x['horizon']) for x in sub], [100*float(x['exact_error']) for x in sub],
                'o-', color=color, label=name)
    ax.set(xscale='log', ylim=(-1, 29), xlabel='Frames per episode at eight resets',
           ylabel='Sign error (%)', title='A    Repeated evidence reaches a limit')
    ticks = [2**i for i in range(1, 8)]
    ax.set_xticks(ticks, ticks)
    ax.legend(loc='center right')
    rep = list(rows('replication'))
    for col, color, label in [('mixture_lower', BLUE, 'Preselected budgets · lower bound'),
                              ('risk_upper', TEAL, 'Adaptive · upper bound')]:
        bx.scatter(range(5), [100*float(r[col]) for r in rep], color=color, s=52, label=label)
    bx.axhline(5, ls=':', color=GREY)
    bx.set(ylim=(0, 14), xlabel='Action sequence', ylabel='Failure probability (%)',
           title='B    Equal-cost bounds in the matched simulator')
    bx.set_xticks(range(5))
    bx.legend(loc='upper left', fontsize=9)
    budgets = [1, 2, 4, 8, 16]
    for method, color in [('mean', GREY), ('linear', BLUE), ('cubic', RED), ('network', TEAL)]:
        cx.plot(budgets, [means[0, 'white', b, method][0] for b in budgets],
                'o-', label=method.capitalize(), color=color)
    cx.set(xscale='log', ylabel='Mean absolute error (rad)', xlabel='Calibration episodes',
           title='C    Hidden velocity and noisy angles, probe 0')
    cx.set_xticks(budgets, budgets)
    cx.legend(ncol=2, fontsize=9)
    for condition, color in [('drift', TEAL), ('jump', RED)]:
        for method, ls in [('independent', '--'), ('pooled', '-')]:
            dx.plot(budgets, [seq[condition, b, method].mean() for b in budgets],
                    marker='o', ls=ls, color=color, label=condition.capitalize()+' · '+method)
    dx.set(xscale='log', yscale='log', xlabel='Episodes per task', ylabel='Error (rad, log scale)',
           title='D    Pooling helps drift and hurts abrupt changes')
    dx.set_xticks(budgets, budgets)
    dx.set_yticks([.05, .1, .2, .5, 1.], ['0.05', '0.1', '0.2', '0.5', '1'])
    dx.legend(fontsize=8, loc='center left', bbox_to_anchor=(0, .69), ncol=2)
    fig.savefig(ROOT/'findings.png', dpi=150)


if __name__ == '__main__':
    plot(*summarize())
