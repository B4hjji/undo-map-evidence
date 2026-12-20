# Internal review of the experiments and implementation

I reviewed commit `ced198f` as an AI referee. I checked the source paper's protocol, the manuscript, experimental plans, simulation and analysis code, and selected trial records. I ran the challenges below in memory against that revision. I did not rerun every training job. This review predates any revisions made in response.

**Recommendation.** Keep the two-state result under the stated observation protocol. Revise the empirical interpretation. A fixed-budget strategy with a different estimator can beat the reported pooled performance. One controller can dispense with calibration altogether.

## 1. Does a direct implementation break the counterexample?

I fitted the individual-row least-squares model described in [Mahajan, Pacchiano and Zhang, §3.3 and Appendix B](https://arxiv.org/pdf/2611.23081) with NumPy’s least-squares solver. For both orientations I enumerated all 256 ordered training histories at eight resets, bias 1/4 and horizon 128. Each regression used all 1,024 rows with alternating actions and the expected source features as responses. I weighted histories by their exact probabilities and assigned a fair coin to ties in the mathematical sign decision.

Both errors were 127413/524288. The smallest observed second-row error in the theorem’s design norm was 0.13258252. No regression was singular.

There is a stronger diagnostic here. For any balanced probe the observed feature second moment is exactly the identity divided by two. The cross-moment of the expected source response with those features is diag(1, bȳ)/2, where ȳ is the mean reading across resets. The fitted map is therefore diag(1, bȳ). Since |ȳ| ≤ 1, the error of its second row in the Σ norm is at least b(1−b)/√2 for every sample size. Under this reading, Lemma B.2 fails even with a fixed horizon as the number of resets increases. This bias alone does not defeat policy transfer. The magnitude shrinks but the fitted sign still follows majority vote. Keep the separate testing argument for Theorem 3.6. Singular designs at a tie arise in the projected mean inversion.

One actual escape is to allow reward feedback during execution and a policy that conditions later actions on that reward. The first action and reward reveal the persistent sign, limiting loss to one. The source paper specifies a feature-based greedy output in §3.3. Make this restriction explicit in both loss arguments. The same example does not rule out a reward-adaptive agent.

## 2. Can an advance choice of budget win?

Yes, if we change the estimator. I used the known simulator and fixed the fitted warp to zero. The original solver took four paths, so I duplicated the first path four times or tiled the first two twice. This leaves the initial states and observations duplicated, adding no information. Call this a check of that implementation, since a solver with fewer nuisance parameters can take different numerical steps.

I first used 1,024 fresh two-path bundles per probe with observation seeds 670000 + p, fixed rotation 0.73 and matched white noise. I observed 375 failures with one unique path and 18 with two across 5,120 bundles. I then repeated the comparison on the original eight-path validation bundles from `replicate.py`, using only the appropriate prefixes. Each probe used 16,384 trials and actions drawn with seed 35 + p.

| Probe | One path failed | Two paths failed |
|---|---:|---:|
| 0 | 1,213 | 65 |
| 1 | 1,086 | 60 |
| 2 | 1,284 | 70 |
| 3 | 1,197 | 65 |
| 4 | 1,284 | 88 |
| Total | 6,064 | 348 |

Choosing one path with probability 0.35 and two with probability 0.65 gives estimated risk (0.35 × 6064 + 0.65 × 348) / 81920 = 2.867% at expected cost 1.65. The neural rule averaged 3.247% at 1.70. I chose this mixture after seeing the paper and the pilot. The cost comparison holds for the pooled mean, and several individual neural probes cost less than 1.65. The physics fit also uses stronger structural assumptions. This is an exploratory challenge to any general efficiency claim. Table 2 restricts its guarantee to the same neural estimator and action schedule, and survives this test.

I found no use of future episodes in the stopping decision. The sum of positive weights cannot decrease, so counting all prefixes below threshold yields the first crossing index after capping. I found no privileged target inputs entering those networks. The risk bounds condition on fitted models, use fresh validation seeds and concern offset error alone.

**Return matters.** I resampled the 1,024 paired bundles within each of five probes 5,000 times using NumPy seed 73160. The adaptive policy gained 5.06 points against fixed two (pointwise 95% percentile interval 3.50 to 6.73) and lost 3.26 points against fixed three (−4.60 to −1.93). Neither comparison shares the adaptive mean cost. Report both as descriptive.

## 3. Can Acrobot ignore the angle offsets?

I reproduced the unchanged, oracle and full-state returns on the 256 matched noisy starts using seeds 420 and 421. I then removed the two angle terms from the controller, retaining positive torque when w − 0.4v ≥ 0 and negative torque otherwise. Wrapped differences cancel any constant offset. Both the unchanged and oracle versions obtained exactly the same return on every start, averaging −93.88. The original rule averaged −98.43 with no correction and −111.25 with the correct offset. These results concern one heuristic and one set of starts. They show why mean angle accuracy cannot stand in for downstream value. They also show why the full-state reference should never be interpreted as a ceiling.

## 4. Statistical and reporting repairs

- The four second-harmonic conditions share calibration streams and evaluation starts. Report 0/1,280 for each warp and identify the pairing. There are 1,280 underlying bundles and 5,120 condition evaluations. At noise 0.10, 19 trials failed only under the joint fit and seven only under the restricted fit. On the third harmonic, these counts were 152 and 44. The latter contrast gives stronger descriptive evidence of misspecification.
- The observer changes both angle and speed estimates. Attribute the gain to the complete observer with known physics. Isolating velocity would require holding the angle input constant across both variants.
- The detector’s matched conditional failure rate was 174/4,590 versus 194/5,120 without rejection. The same four observed paths support the fixed-four estimator, which had 62 failures and accepted everyone. Retain this comparison and state that zero acceptances leave conditional risk undefined.
- The continuous simulations have hidden velocity and noisy observations. They illustrate sensor calibration outside the exact linear theorem. They cannot establish the theorem's failure or the performance of the original LUMOS implementation.
