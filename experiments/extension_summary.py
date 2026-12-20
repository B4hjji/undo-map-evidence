"""Summarise new experiments. Keep calibration bundles as the sampling unit."""
import csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize import rows, write, BLUE, RED, TEAL, GREY


def groups(file, keys):
    data = defaultdict(list)
    for r in rows(file):
        data[tuple(r[k] for k in keys.split())].append(r)
    return data


def array(group, key):
    return np.array([float(r[key]) for r in group if r[key] != ''])


def paired(delta):
    x = delta.reshape(5, 256)
    rng = np.random.default_rng(912)
    results = np.zeros(5000)
    for d in x:
        results += d[rng.integers(0, 256, (5000, 256))].mean(1)/5
    return [delta.mean(), *np.quantile(results, [.025, .975])]


def summary():
    detector = []
    for (label,), g in groups('sensor_trials', 'condition').items():
        assert len(g) == 5120
        for method in ['adaptive', 'fixed4']:
            cost = array(g, 'adaptive_cost') if method == 'adaptive' else np.full(len(g), 4)
            err = array(g, method+'_error')
            for gated in [False, True]:
                keep = array(g, 'score') <= array(g, 'cutoff') if gated else np.ones(len(g), bool)
                spent = np.where(keep, np.maximum(cost, 4), 4) if gated else cost
                bad = (err > .1) & keep
                conditional = bad.sum()/keep.sum() if keep.any() else ''
                detector.append([label, method, int(gated), spent.mean(), (spent-cost).mean(),
                                 keep.sum(), len(g)-keep.sum(), bad.sum(), keep.mean(),
                                 bad.mean(), conditional, int(keep.mean() >= .8 and conditional <= .05)])
    write('gate', 'condition method gated resets net_extra accepted rejected failures coverage all_risk conditional_risk passes', detector)
    obs = []
    for (label,), g in groups('filter_trials', 'condition').items():
        d, o = array(g, 'difference'), array(g, 'observer')
        obs.append([label, array(g, 'error').mean(), d.mean(), o.mean(), *paired(o-d)])
    write('observer', 'condition mae difference observer gain low high', obs)
    ac = []
    for key, g in groups('acrobot', 'condition episodes method').items():
        e, returns = array(g, 'max_error'), array(g, 'return')
        ac.append([*key, e.mean() if e.size else '', (e>.1).mean() if e.size else '',
                   returns.mean(), (returns>-500).mean()])
    write('two_link', 'condition episodes method error failure mean_return solved', ac)
    inv = []
    data = groups('inverse', 'condition method')
    for key, g in data.items():
        assert len(g) == 1280
        e, r = array(g, 'error'), array(g, 'return')
        ref = data[key[0], 'rotation']
        assert all((a['probe'], a['trial']) == (b['probe'], b['trial']) for a,b in zip(g, ref))
        inv.append([*key, e.mean(), (e>.1).sum(), (e>.1).mean(), array(g,'sensor_rmse').mean(),
                    r.mean(), *paired(r-array(ref, 'return'))])
    write('inverse_summary', 'condition method mae failures risk sensor_rmse mean_return gain_vs_rotation low high', inv)


def plots():
    plt.rcParams.update({'font.size': 10, 'text.color': '#18283f', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False,
                         'axes.edgecolor': '#b5bcc6', 'axes.titleweight': 'bold',
                         'axes.titlelocation': 'left', 'legend.frameon': False})
    fig, (a,b) = plt.subplots(1,2,figsize=(10,3.3), layout='constrained')
    for ax in (a,b):
        ax.grid(axis='y', color='#e6eaf0')
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
    d = list(rows('dependence'))
    bl = [x for x in d if x['kind']=='block']
    a.plot(range(5),100*array(bl,'exact_optimal'),'-',color=BLUE,label='Exact error')
    a.scatter(range(5),100*array(bl,'sim_projection'),s=42,facecolor='white',
              edgecolor=RED,zorder=4,label='Simulated projection')
    a.set_xticks(range(5), [1,2,4,8,16])
    a.set(title='A    Equal frame counts, different evidence', xlabel='Repeated frames per block',
          ylabel='Orientation error (%)',ylim=(0,27))
    a.legend(loc='upper left')
    rf = [x for x in d if x['kind']=='refresh']
    x = np.arange(5)
    b.bar(x-.18,100*array(rf,'exact_majority'),.36,color=GREY,label='Majority')
    b.bar(x+.18,100*array(rf,'exact_optimal'),.36,color=TEAL,label='Likelihood')
    b.set_xticks(x, ['0', '1/16','1/4','1/2','1'])
    b.set(title='B    Refresh times hidden', xlabel='Refresh probability per transition',
          ylabel='Orientation error (%)',ylim=(0,27))
    b.legend()
    fig.savefig('results/dependence.png',dpi=180)
    fig, (a,b) = plt.subplots(1,2,figsize=(10,3.7), layout='constrained')
    for ax in (a,b):
        ax.grid(axis='x', color='#e6eaf0')
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
    labels = ['white','moderate','strong','warp-0.1','warp0.1','warp-0.2','warp0.2','third']
    inv = {(r['condition'],r['method']):r for r in rows('inverse_summary')}
    y = np.arange(len(labels))
    for i,(name,col,legend) in enumerate([('network',GREY,'Network'),('rotation',BLUE,'Offset fit'),
                                          ('joint',TEAL,'Joint fit')]):
        for ax,metric,scale in [(a,'risk',100),(b,'mean_return',1)]:
            v = [scale*float(inv[key,name][metric]) for key in labels]
            ax.scatter(v,y+.22*(i-1),s=27,label=legend,color=col,marker=['s','^','o'][i])
    for ax in (a,b):
        ax.set_yticks(y, ['Noise 0.03','Noise 0.06','Noise 0.10','Warp −0.10','Warp +0.10',
                          'Warp −0.20','Warp +0.20','Third harmonic'])
        ax.invert_yaxis()
    a.axvline(5,color=RED,ls=':',lw=1.2)
    a.set(title='A    Offset error above 0.1 rad',xlabel='Failure rate (%)')
    b.set(title='B    Control with a causal observer',xlabel='Return over 200 steps (higher is better)')
    a.legend(loc='upper right',fontsize=9)
    fig.savefig('results/inverse.png',dpi=180)


if __name__ == '__main__':
    summary()
    plots()
