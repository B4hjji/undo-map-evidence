# How to navigate the experiments

Run commands from the repository root. The [replay script](../reproduce.sh) runs the tests, generates the trial records and builds the summary tables in order. The plans below were written in stages during development. They were never publicly preregistered.

| Study | Protocol | Implementation | Main results |
|---|---|---|---|
| Two-state example | [Initial questions](protocol.md) | [Sign test](../experiments/binary.py), [rational enumeration](../experiments/audit.py) | [Horizon and bias](../results/binary.csv) |
| Noisy Pendulum and six tasks | [Design](protocol.md) | [Dynamics](../experiments/control.py), [estimators](../experiments/transfer.py), [analysis](../experiments/summarize.py) | [Overview](../results/findings.png), [paired comparisons](../results/paired.csv) |
| Stopping | [First approach](stopping-plan.md), [risk check](risk-plan.md) | [Intervals](../experiments/stopping.py), [learned weights](../experiments/risk.py) | [Coverage](../results/coverage.csv), [risks](../results/risk.csv) |
| Fixed and adaptive budgets | [Replication](replication-plan.md) | [Five schedules](../experiments/replicate.py) | [Bound table](../results/replication.csv), [returns](../results/returns.csv) |
| Hidden refreshes and other sensors | [Extension](extension-plan.md) | [Path likelihood](../experiments/dependence.py), [observer and detector](../experiments/sensors.py), [Acrobot](../experiments/acrobot.py) | [Observer](../results/observer.csv), [two-link scores](../results/two_link.csv) |
| Physical calibration | [Model comparison](inverse-plan.md) | [Solver](../experiments/inverse.py), [summaries](../experiments/extension_summary.py) | [Figure](../results/inverse.png), [errors and returns](../results/inverse_summary.csv) |
| Stronger comparator | [Follow-up](referee-plan.md) | [Paired trial](../experiments/challenge.py), [paired summaries](../experiments/review_summary.py) | [Trials](../results/challenge_trials.csv), [intervals for earlier returns](../results/return_intervals.csv) |

The four modelled warp conditions reuse the same 1,280 underlying draws. The 20,480 follow-up bundles are separate from the original 81,920 validation bundles. The mixture failure rate integrates over the random choice of one or two paths. It has no single integer failure count.
