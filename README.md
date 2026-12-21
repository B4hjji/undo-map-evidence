# How many resets does an undo map need?

[**Working paper** · 12 pages](Reset-evidence.pdf) · [**Illustrated guide** · 8 pages](Understanding-undo-maps.pdf) · [Mathematical supplement](docs/theory.md) · [Review and revisions](docs/revision.md)

A robot gets 128 readings from a sensor that might be wired backwards. How much can it learn about the wiring? In a two-state model with eight resets, the best worst-case error is **24.30%** when each episode repeats one sign. It falls to **0.21%** when every frame gives an independent draw. Both experiments have the same matrix of expected features.

![At a fixed budget of 128 frames, orientation error rises as observations repeat. When refreshes are hidden, likelihood weighting can outperform majority vote.](results/dependence.png)

*Eight episodes of 16 frames each, with a positive state probability of 5/8. Panel A varies the length of a repeated block. Panel B varies the chance of a new draw at each step.* [Data](results/dependence.csv) · [Calculation](experiments/dependence.py)

## What the examples establish

This is an independent study of [Learning to Undo](https://arxiv.org/abs/2611.23081) by Mridul Mahajan, Aldo Pacchiano and Xuezhou Zhang. It examines the horizon dependence in [Theorem 3.6](https://arxiv.org/pdf/2611.23081#page=7) and the [regression argument](https://arxiv.org/pdf/2611.23081#page=12).

1. **Repeated observations.** With a persistent state, a balanced sequence of actions gives full rank while each episode contributes just one independent sign. At eight resets and bias 1/4, every learner has at least a 24.30% chance in some world of returning a policy whose worst-start expected loss is at least half the horizon. This conflicts with a uniform square-root horizon rate up to logarithms as the horizon grows. It does not identify a first violating horizon.
2. **Independent observations.** A different example makes two ordinary least-squares fits prefer the same button in every state. At eight paths their reset-averaged loss reaches one eighth of the horizon with probability tending to one as paths grow longer. This failure depends on the estimator.
3. **A sufficient condition.** [Projecting before inversion](experiments/projected.py) yields a bound that accounts for dependence across frames. It requires an appropriate temporal basis and pointwise transfer of action values. The bound can be uninformative at small sample sizes.

The first result assumes unpaired target resets, no privileged labels and a frozen policy using only time and current features. **One observed reward can defeat the example** if the policy can use it to choose later actions. The simulations use independent implementations. They do not reproduce the original LUMOS benchmark runs.

## Reproduce the calculations

From the repository root, the exact eight-reset check uses only Python’s standard library and the included replication table.

```sh
python3 experiments/audit.py
```

The first two outputs are the orientation error `127413/524288` and the optimal equal-prior mean loss per step `14536989/67108864`. The latter uses one additional observation during evaluation. The script also checks the five budget comparisons.

For the full CPU run, use Python 3.12. The recorded environment was Python 3.12.4 on Apple silicon. The script regenerates the contents of `results/` and takes about two minutes on the tested machine after installation. Numerical and rendering differences are possible across systems.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./reproduce.sh
```

Run only the 23 tests with `python -m unittest discover -s experiments -v`. To rebuild the PDFs from [paper.typ](paper.typ) and [guide.typ](guide.typ), install the separate typesetting dependency and compile both files.

```sh
python -m pip install -r requirements-paper.txt
python build_paper.py
```

## What happened in simulation?

| Question | Finding | Evidence |
|---|---|---|
| Does learning when to stop help? | Across 81,920 matched Pendulum trials, the neural rule averaged 1.70 resets with 3.25% failures. It beat advance budgets using the same estimator at equal or lower mean cost. | [Bounds by probe](results/replication.csv) |
| Does that advantage survive a stronger estimator? | On 20,480 fresh trials at one offset, a physics-based mixture averaged 1.65 resets with 2.84% expected failures. Neural stopping averaged 1.70 with 3.40%. | [Paired comparison](results/challenge.csv) |
| Can the detector reliably reject unfamiliar sensors? | Only three of twelve conditions met both the coverage and risk targets. | [Acceptance counts](results/gate.csv) |
| Does a more flexible physical model help? | Each of four modelled warps gave 0/1,280 failures on shared draws. A third harmonic gave 200/1,280. | [Paired failures](results/warp_pairs.csv) |
| Does calibration always improve control? | On Acrobot a velocity-only controller earned identical returns with and without correcting constant offsets on all 256 tested starts. | [Controller check](experiments/test_referees.py) |
| Should estimates carry over between tasks? | Pooling helped under slow drift and hurt under independent jumps. | [Six-task streams](results/sequential.csv) |

Pendulum calibration failure means an absolute wrapped angle error above 0.1 radians. Control return is a separate outcome. The physical model uses known dynamics. The comparison measures episode cost and leaves computation time open.

## Research record

- [Experiments and protocol index](docs/experiments.md) · [Methods and initial results](docs/study.md) · [All results](results/)
- [Source notes](docs/sources.md) · [Prior work and proof audit](docs/review.md) · [Original authors’ response on sampling](https://openreview.net/forum?id=pKncWGhXfk&noteId=V4en58WIrp)
- [Proof review](docs/referee-proof.md) · [Theory review](docs/referee-theory.md) · [Experimental review](docs/referee-experiments.md) · [Responses](docs/revision.md)

**Status and attribution.** AI was used as a tool to assist with writing and creating some of the code for the experiments, while oversight and most of the work remained with humans. Tools used were NeoHorse 1 9B GGUF and Qwen 3.5 4B GGUF. Three AI agents challenged the draft. The work has no established priority or Boston University affiliation. This public snapshot includes the study protocols and excludes personal notes and local development history. The Acrobot implementation adapts Gymnasium equations under the [included MIT notice](docs/Gymnasium-LICENSE.txt).
