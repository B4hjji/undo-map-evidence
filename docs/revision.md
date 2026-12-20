# What changed after the internal review?

Revision IDs below refer to the original local development history. This public snapshot omits that history and personal study notes. The mathematical and experimental reports retain their original findings. File references have been updated to the public layout.

Three AI agents received separate assignments to challenge the same draft, commit `ced198f`. The [proof reviewer](referee-proof.md) checked the source theorem and reductions. The [theory reviewer](referee-theory.md) checked the proposed repair, temporal dependence and alternative constructions. The [experimental reviewer](referee-experiments.md) checked the code, explored competing estimators and questioned the control metrics. They returned separate reports before seeing the revision. Each checked the relevant revised sections in a second pass. These are correlated assessments from AI systems. No independent human referee has reviewed this work.

**Verdict.** The first counterexample survives for frozen policies under the unpaired, reward-free observation protocol. The new second example shows that a particular regression can choose the wrong action even with independent frames. The broader claim that neural stopping saves samples against other estimators did not survive.

## 1. Mathematical objections

| Challenge | Outcome and revision |
|---|---|
| Allow learning from rewards at deployment. | This defeats the persistent example. One observed reward reveals the state. §§1 and 2a now fix the information available during training and execution. Paired latent labels, shared starts and controlled resets also change the problem. |
| Let the robot use a policy that never guesses the orientation. | §2 decodes the orientation from that very policy. It places training randomness outside the value and action randomness inside. A decoder error forces expected loss of at least half the horizon at a reachable start. |
| Average over the initial distribution. | §2.1 gives a second reduction and the sharp minimax tail for either loss. The event includes equality. The two thresholds at horizon 128 and bias 1/4 are 64 and 48. The harder world can differ. |
| Demand random probes or growing sample size. | §2.1 treats both alternatives. The balanced fixed probe already suffices for the displayed theorem. Count every independent reset over all iterations. The analysis does not presume a free oracle for the target Gram matrix. |
| Compare to the original rate numerically. | §2 states the full rate and threshold from [Theorem 3.6](https://arxiv.org/pdf/2611.23081#page=7). The separation concerns arbitrarily large horizons. The threshold at 116 is no finite-sample violation. |
| Avoid the tie case or change how regression is implemented. | §2.2 covers individual rows and timewise averages. Both give the wrong sign on a strict majority against the truth, with probability 13.74% per world. Only the average design is singular on ties. The pooled estimate violates the vanishing error claim in [Lemma B.2](https://arxiv.org/pdf/2611.23081#page=12) under the individual-row interpretation. |
| Make every frame independent. | This removes the persistence obstacle. The theory reviewer supplied a second construction specific to unconstrained regression without an intercept. §2.2 includes its complete calculation. At eight paths both fits eventually prefer the positive action everywhere. The average loss is one eighth of the horizon. A learner exploiting the encoding directly succeeds. |
| Infer good control from matching feature means. | This inference failed. §5 and the [supplement](theory.md) now require pointwise transfer of action values. They use an operator norm. The [entrywise example](referee-theory.md#5-additional-issue-in-the-source-proof) tests a deterministic inequality on a supplied estimate. It makes no claim that the original algorithm returns that estimate. |
| Treat the proposed sufficient bound as a guarantee at eight resets. | §5 gives the covariance at both endpoints. The persistent example needs more than 150 resets just to meet this proof’s conditioning requirement. This is a limitation of that proof. |
| Choose a budget by minimising affinity. | §4 adds a concrete reversal. At total cost 16 and reset cost 7, the lower affinity leads to a higher exact decision error. |

The [additional checks](../experiments/test_referees.py) enumerate the individual and aggregate fits, use rational binomial sums for the second construction, test both covariance endpoints and verify the affinity reversal. The original [audit](../experiments/audit.py) enumerates all 256 histories, both orientations and the four deterministic action tables. The two least-squares interpretations refer to §3.3 and Appendix B of the source paper. They are distinct from the practical neural objective and from the proposed projected estimator.

## 2. Empirical challenges

**The stronger baseline won on average.** The reviewer tried a simulator fit by duplicating prefixes in the original four-slot solver. That pilot motivated a [local plan](referee-plan.md) committed as `1d22b19` before generating fresh test bundles. The revised solver estimates a separate start for each actual path. The [paired trial data](../results/challenge_trials.csv) and [summary](../results/challenge.csv) cover 20,480 fresh bundles. The 35% one-path and 65% two-path mixture averaged 2.8425% expected failures at cost 1.65. Neural stopping gave 696 failures, or 3.3984%, at mean cost 1.6966. The expected mixture integrates out the random budget choice. Its risk has no integer failure count.

The advantage covers those five fitted schedules at offset 0.73 under matched noise. Neural stopping was cheaper on three schedules. The physical solver requires the equations of motion and has different computational costs. The grid of initial offsets may affect results under other rotations. The comparison in §6.2 is exploratory. Table 2 still compares advance budgets for the same fitted estimator at the same or lower mean cost.

**A solver failure remains visible.** A noiseless synthetic path exposed a local search failure. The two retained starts missed the true angle by 2.63 rad. Retaining all twelve recovered the correct value on this case. The solver now permits both options. The recorded results keep two starts throughout, including this limitation. The test preserves the failing input and checks both behaviours.

**The original experiments answer narrower questions.** The [paired return intervals](../results/return_intervals.csv) favour stopping over two episodes and favour three over stopping. The [paired warp counts](../results/warp_pairs.csv) use 1,280 shared bundles per condition. Four zeros cannot be presented as 5,120 independent draws. The observer changes both angle and speed. The detector misses many distortions. The Acrobot velocity-only ablation matched uncorrected and oracle offsets at every tested start. Its mean return was −93.88. It was chosen after the earlier experiment. It offers no guarantee for another controller or sensor.

## 3. Recheck the decisions

From the project root with dependencies installed, run the commands below.

```sh
python experiments/audit.py
python experiments/test_referees.py -v
python experiments/challenge.py
python experiments/review_summary.py
```

The first two commands check the mathematics and numerical edge cases. The third retrains the matched models and regenerates the new paired records. The last reconstructs the bootstrap and paired failure counts. The [README](../README.md) explains the complete replay. The [study guide](../Understanding-undo-maps.pdf) works through the reasoning by hand.

The [previous literature search](review.md) documents nearby questions about identifiability and stochastic rollouts. The new construction was developed during internal review. Neither example has an established priority claim. The review required no upload, submission or contact with the authors.

**Final replay.** A fresh local checkout of computational revision `0696c67` used the existing pinned Python environment. With the results directory moved aside, the suite passed all 23 tests and regenerated the tracked simulation outputs in about 82 seconds. Both PDFs rebuilt byte for byte. Git reported no differences. This checks reproducibility on the same computer.


## 4. Checks against two further sets of comments

The supplied comments prompted a comparison of the rendered PDF, the editable equations and the [source preprint](https://arxiv.org/pdf/2611.23081v1). Several expressions lost superscripts, grouping or square roots in transcription. The following clarifications are included in the academic preprint.

- **Growth in §2.1.** The original source already set $H=2^n$, doubling the horizon with each additional reset. If the horizon instead grew as $2n$, the objection about hidden logarithms would apply. The full identity is now displayed. The fixed-confidence proof in §2 is independent of this variant.
- **Information available.** Page 6 of the preprint uses an open-loop sequence. In the persistent example, even adapting training actions cannot create more information about the sign. The counts argument extends to policies that remember their own actions and readings within one reward-free evaluation episode. Additional independent episodes change the experiment.
- **Normalisation and estimator.** The feature scale is $1/\sqrt{2}$ and the reward is $(az-1)/2$. Hence the two rewards are zero and minus one. Lemma B.2 on page 12 bounds a fixed row in the design norm. The analysis on page 13 invokes least squares. The word “ridge” occurs in the title of the cited regression reference. The pooled and timewise fits have respective coefficients $b\mu_y$ and $b/\mu_y$ off ties. The second example’s determinant is $1/4096$.
- **Path likelihood.** In §3, the inverse hyperbolic tangent takes the argument $rb/(2-r)$, which belongs to $[0,b]$. The added transition formula shows why conditional probabilities enter. The proof of affinity uses a constant row sum of the geometric mean matrix and needs no symmetry assumption on either original chain.
- **Projection.** Section 5 states the dimension and injectivity requirements. Appendix A includes the independent-block proof. It improves the confidence dependence under stronger assumptions and does not assume that hidden refreshes form fixed independent blocks.
- **Rounding and paired draws.** Table 3 pools 34,747 resets over 20,480 trials before rounding to 1.697. Section 8 treats the four warp conditions as paired. The public NeurIPS [forum](https://openreview.net/forum?id=pKncWGhXfk) and the [workshop record](https://openreview.net/forum?id=Rw9HgrdNxX) are separate. Failure to find an earlier example does not establish priority.
