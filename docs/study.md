# How many resets does a transfer agent need?

*Working research report for independent review. All data are simulated.*

## 1. Question and design

A team has a reliable pendulum controller. The replacement sensor has an unknown zero angle and no velocity channel. Can a short, reward-free calibration tell the controller when to stop gathering data? A trajectory can contain a large number of redundant measurements. A different starting position can reveal motion that the first trajectory never showed.

[Mahajan, Pacchiano and Zhang](https://arxiv.org/pdf/2611.23081) align feature statistics under common action sequences. Their Appendix E already tests missing pixels and stale images. The [mathematical note](theory.md) identifies a case where per-time means have full rank yet repeated measurements supply no new evidence. This motivates measuring calibration in independent resets. The pendulum study tests a way of allocating those resets. Its results do not prove the mathematical claim.

## 2. What the agent sees

[control.py](../experiments/control.py) implements batched Pendulum-v1 physics with angle $\theta$, angular velocity $\omega$, torque $u$ and a 0.05 second time step. A test checks 800 transitions and rewards against Gymnasium. A PyTorch value iteration solver uses 256 angles, 201 velocities, five torques, 200 backups, bilinear interpolation and discount 0.98. Evaluation uses undiscounted 200-step returns. The full-state reference averaged −142.23 over a separate set of 512 starts.

The sensor reports the unit complex number

$$
z_t=\exp(i[\theta_t+\alpha+c\sin(2\theta_t)+\epsilon_t]).
$$

The task offset $\alpha$ is constant throughout adaptation and evaluation. The matched condition has $c=0$ and independent Gaussian errors with standard deviation 0.03 rad. Stress tests remove noise, raise it to 0.10 rad, introduce stationary AR(1) noise with correlation 0.90 and marginal standard deviation 0.03, or introduce $c=0.25$ with 0.03 white noise. In the last case, estimating only an offset cannot undo the entire sensor function.

Each reset gives 16 observations from 15 common open-loop torques sampled uniformly on $[-2,2]$. The source and target start independently. No fitting routine sees target rewards or paired states. Evaluation subtracts the estimated offset and uses a wrapped one-step difference divided by 0.05 to estimate velocity, starting at zero. Differencing also amplifies noise. Even the offset oracle has this limitation.

## 3. Four estimators and two controls

All four estimators train on the same 8,192 source paths with simulated 0.03 rad noise per action schedule. Each returns the angle of the sum of its per-path complex votes.

1. **Mean alignment** uses $\sum_t z_t\overline{\mu_t}$ with source mean $\mu_t$. This solves squared-error rotation alignment of timewise means. It is a restricted comparison inspired by LUMOS. It uses neither the paper's complete loss nor its training pipeline.
2. **Linear weighting** fits complex ridge weights on source paths to predict the constant 1, with penalty $10^{-5}$ on the squared coefficient norm and mean squared residual loss.
3. **Cubic weighting** adds $z_{t-k}z_{t+k}\overline{z_t}$ for every valid time and $k=1,\ldots,5$. A phase shift rotates these products by the same angle as a single frame. They can capture local changes in motion.
4. **Relative-path network** feeds the real and imaginary parts of $z_t\overline{z_0}$ to a 32–64–64–2 multilayer perceptron with SiLU activations. It predicts the conjugate initial source orientation including measurement noise. Multiplication by the observed first frame converts the output into a vote for the offset. Training uses Adam, learning rate 0.002, 50 epochs, batches of 256. The target path determines the vote without a target label.
5. **Oracle and unchanged** subtract the true offset or zero. Neither recovers hidden velocity directly.

The [first protocol](protocol.md) specified the cubic-versus-linear comparison. The neural baseline was optional. Each of two schedules used 256 independent target bundles, six evaluation starts per bundle and method, common random numbers and five nested budgets. A bundle index identifies a draw within a seeded random stream. Intervals use 5,000 paired percentile resamples of bundles, conditional on a fitted model. Secondary comparisons are descriptive.

| Probe 0, four resets | Mean absolute error (rad) | Return |
|---|---:|---:|
| Unchanged | 1.460 | −1,210.5 |
| Mean alignment | 0.316 | −675.4 |
| Linear | 0.278 | −657.1 |
| Cubic | 0.110 | −508.1 |
| Network | 0.034 | −445.4 |
| Offset oracle | 0 | −434.2 |

Cubic minus linear error was −0.168 rad (paired 95% interval −0.194 to −0.143). Return increased by 149.1 points (127.8 to 171.0). The network's error was lower still. In probe 1 it averaged 0.034 rad versus 0.101 for cubic. Under sensor warp, cubic lost to linear on probe 0, with 0.434 versus 0.376 rad. See [means](../results/means.csv) and [paired differences](../results/paired.csv).

## 4. Two ways to decide when to stop

**First attempt.** Fit error scales on simulated paths and use a split conformal quantile of the maximum normalised error over all five prefixes. Rotation leaves the score unchanged. With exchangeable simulator and target bundles under the matched law, the usual rank argument gives at least 95% simultaneous marginal coverage over calibration and test draws. It does not give conditional coverage for a realised calibration set. The weighted variant averaged 6.71 resets. Its measured simultaneous coverage was 94.63% on 2,048 matched targets. The first fixed budget with a calibrated radius below 0.1 rad was four. The adaptive intervals cost more. This first comparison used only powers of two and selected a fixed budget from the calibration data. Treat it as exploratory. See [coverage](../results/coverage.csv) and [radii](../results/radii.csv).

**Second attempt.** Commit to a single stopping rule and test its failure probability on separate simulations. For a vote with angle error $e$, fit a second network to predict a positive weight $w$ by minimising

$$
w(2-2\cos e)-\log w.
$$

The conditional optimum before clipping is inverse expected squared chord distance. Its inputs are relative frames, so the weight cannot change under a global rotation. Training uses 32,768 new source paths, the same hidden widths, one output, log weights clipped to $[-2,9]$, Adam at 0.003, 50 epochs and batches of 512. The vote is normalised before weighting. Sum weighted votes until cumulative weight crosses a threshold or eight episodes have elapsed. The first threshold on a 240-point geometric grid from 1 to 100,000 giving at most 3.5% failures on 4,096 separate eight-episode source bundles is frozen. Failure means absolute wrapped error above 0.1 rad, about 5.73°. This tolerance was chosen after the first control study.

The initial [validation](../results/risk.csv) used 8,192 new source bundles. The adaptive rule's one-sided upper risk bound was 4.04%, with three the smallest fixed budget below 5% by that test. In 4,096 new matched targets it used 1.839 episodes and failed on 129. The heavy-noise and warp variants failed on 1,660 and 1,853 of 4,096 respectively. **A source certificate can fail badly under a changed sensor law.**

## 5. A fair comparison at the same expected cost

The [replication plan](replication-plan.md) fixed five action schedules and independent validation draws. Each fitted pair of networks has its own frozen threshold. Probe 0 reuses the first trained models. All five use fresh validation data. The first two schedules had appeared in the earlier control experiment. The five are case studies, not a random sample of all possible tasks.

**Why a simulated angle suffices.** Multiplication of the full observation path by $e^{i\alpha}$ cancels from all relative inputs. Each vote rotates by that factor, every weight and the stopping time stay fixed, and subtracting the new true angle removes the rotation. Thus the joint law of cost and absolute error is identical at every fixed offset with the same underlying path and noise law. This argument is exact in real arithmetic, apart from degenerate zero-resultant votes. Replication uses 0.73 rad. This property does not equate different noise laws.

**Statistical comparison.** Each schedule uses 16,384 independent bundles, each with eight potential episodes. Only the prefix up to stopping contributes to the adaptive decision. Simulating unused suffixes permits paired comparisons. The cost measures deployment samples, excluding unused suffixes, evaluation and source training. At 1.70 resets this is 25.5 transitions on average. The full simulation used more computation.

For each schedule, invert one-sided Bernoulli Chernoff tails for the adaptive failure probability (upper) and eight fixed failure probabilities (lower). At empirical frequency $p$, solve $N\,D_{\rm KL}(p\|q)=\log(1/\delta)$ on the appropriate side of $p$, using 0 or 1 for boundary endpoints. The expected adaptive cost is bounded above by the sample mean plus $7\sqrt{\log(1/\delta)/(2N)}$ because it lies in $[1,8]$. Allocate $\delta=0.05/50$ to each of the ten statements per schedule. A union bound gives at least 95% joint confidence for this family conditional on the frozen models.

Let $L_b$ denote the fixed-budget lower bounds and $C$ the adaptive upper cost. Minimise $\sum_b q_b L_b$ over all distributions on budgets 1–8 with $\sum_b bq_b\le C$. A vertex uses one budget or two with the cost constraint tight. [replicate.py](../experiments/replicate.py) enumerates both. Relaxing the competitor's cost to $C$ can only lower this floor. This accounts for every advance randomisation between these budgets **using the same weighted estimator and probe**, separately for each schedule. A different estimator, a different probe or redistribution of budget across schedules falls outside the comparison.

| Probe | Mean resets | Cost upper | Failure | Adaptive upper | Advance mixture lower |
|---|---:|---:|---:|---:|---:|
| 0 | 1.837 | 1.939 | 3.10% | 3.63% | 6.37% |
| 1 | 1.537 | 1.639 | 3.53% | 4.09% | 10.20% |
| 2 | 2.024 | 2.126 | 3.12% | 3.65% | 7.98% |
| 3 | 1.558 | 1.660 | 3.35% | 3.90% | 9.38% |
| 4 | 1.542 | 1.644 | 3.14% | 3.67% | 8.94% |

The bounds separate on every schedule. Across 81,920 bundles the observed totals were 139,264 resets and 2,660 failures. The smallest per-schedule separation between the bounds was 2.74 percentage points. The confidence statement concerns the five individual comparisons. It is not a population guarantee over new schedules.

On the first 1,024 bundles per schedule, each evaluated on six fresh starts, mean returns were −441.36 adaptive, −446.42 fixed two, −438.10 fixed three and −431.69 with the true offset. Higher is better. **Three fixed episodes earned a better average return.** Tolerance failures and return measure different things. See [counts and bounds](../results/replication.csv) and [returns](../results/returns.csv).

## 6. Transfer through six consecutive tasks

Using the cubic estimator on probe 0, compare a fresh estimate, cumulative pooling and a running sum that halves old evidence each task. Simulate 256 six-task streams with Gaussian offset increments of standard deviation 0.04 rad or independent uniform offsets. Average tasks 2–6 within a stream before resampling. At four episodes per task, pooling reduced mean error from 0.109 to 0.071 rad with drift. With independent jumps it raised error from 0.105 to 0.954. Halving old evidence still gave 0.379. With slow drift, two pooled episodes per task averaged 0.090 rad, below four fresh episodes. This is a sample comparison for offset estimation only. Each task has the same underlying physics and reward. [All budgets and intervals](../results/sequential.csv)

A [subsequent experiment](../results/gate.csv) tested a rejection rule using relative paths. It met both the coverage and risk targets in only three of twelve conditions. A constant unmodelled bias is indistinguishable from the offset itself. Any detector needs an explicit class of detectable shifts.
