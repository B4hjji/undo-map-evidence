# Sources and scope of the novelty check

## 1. Primary record

Mridul Mahajan, Aldo Pacchiano and Xuezhou Zhang, *Learning to Undo: Transfer Reinforcement Learning under State Space Transformations*, arXiv:2611.23081v1, 17 November 2026. The [abstract](https://arxiv.org/abs/2611.23081), [PDF](https://arxiv.org/pdf/2611.23081), [NeurIPS poster 149546](https://neurips.cc/virtual/2026/poster/149546) and [author repository](https://github.com/MridulMahajan44/neurips2026-learning-to-undo) identify the paper. The repository had a README announcing forthcoming code when checked. This project is an independent implementation.

- Pages 3–5 describe the feature-only reward-free adaptation setting, distributional matching and Algorithm 1. Pages 6–7 state the linear assumptions and Theorem 3.6. Pages 12–13 contain the performance and regression arguments. These are the basis of the [theory note](theory.md).
- Pages 7–9 and Appendices C–E describe the control experiments, transformations, training and robustness tests. Table 1 on page 15 reports 50,000-sample mean returns of 118.96 for exact PixelCartPole and 57.68 for 10% sticky frames. This motivated testing temporal information and hidden velocity. No numerical comparison is made across their environment and ours.
- The [conference index entry](https://jalammar.github.io/neurips_2026/p/149546/) links to [OpenReview forum pKncWGhXfk](https://openreview.net/forum?id=pKncWGhXfk). The [later audit](review.md) checked the three public NeurIPS reviews and author replies. In [item 2 of the response to xqKP](https://openreview.net/forum?id=pKncWGhXfk&noteId=V4en58WIrp), the authors describe independent resets without paired initial states.
- [Pacchiano's homepage](https://www.aldopacchiano.ai/) links to [Google Scholar](https://scholar.google.com/citations?user=no_BfYgAAAAJ&hl=en). [BU's Faculty of Computing & Data Sciences](https://www.bu.edu/cds-faculty/2023/08/01/four-new-faculty-members-join-the-cds-community/) describes his interests in statistical learning and sequential decisions.
- SHA-256 of the examined 15-page PDF was `1cf555b7aa4e3066ec357b1aabf1848a7521ad600df0149c7cbd96b0cf7a9279`. The PDF is excluded from the repository.

## 2. Closest work checked

The first two rows concern the technical assumptions or implementation directly. The other entries are scope checks based on the linked abstracts. They do not establish priority.

| Source and locator | What it contributes |
|---|---|
| Hsu, Kakade and Zhang, [Random Design Analysis of Ridge Regression](https://www.cs.columbia.edu/~djhsu/papers/ridge-focm.pdf), 2014, §2.3, p. 572 | The sampling model uses independent copies. This is where the distinction between episodes and frames enters the theory audit. |
| Farama Foundation, [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/), observations, rewards and starting state, plus installed Gymnasium 1.4.0 | Source mechanics and simulator reference. The batched step uses the same equations. See the [MIT notice](Gymnasium-LICENSE.txt). |
| Gupta, Moskovitz, Alvarez-Melis and Pacchiano, [Transfer RL via the Undo Maps Formalism](https://arxiv.org/abs/2211.14469), 2022 | Undo maps and matching trajectories precede the BU paper. Using trajectories alone is not an originality claim. |
| Zhang et al., [Learning Cross-Domain Correspondence for Control with Dynamics Cycle-Consistency](https://arxiv.org/abs/2012.09811), 2020 | Temporal consistency for cross-domain control is established prior work. |
| Tu, Frostig and Soltanolkotabi, [Learning from many trajectories](https://jmlr.org/papers/v25/23-1145.html), JMLR 25(216), 2024 | Studies the relationship between independent trajectories and dependent examples. The distinct issue here is a specific undo-map value bound and a reward-free two-world test. |
| Abas, Bendory and Sharon, [The generalized method of moments for multi-reference alignment](https://arxiv.org/abs/2103.02215), 2021 | Moment weighting for noisy group alignment has precedent. Our ridge features are a restricted construction for a common offset. |
| Zhou, Lindemann and Sesia, [Conformalized Adaptive Forecasting of Heterogeneous Trajectories](https://proceedings.mlr.press/v235/zhou24l.html), ICML 2024 | Prior work on simultaneous coverage along a path. This informed the first stopping comparison. |
| Angelopoulos et al., [Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control](https://arxiv.org/abs/2110.01052), 2021 | Independent validation of predictive risk predates this experiment. Here the validation concerns an entire stopping rule and a constrained comparator. |
| Cortinovis, Battaglia and Caron, [SLICE: Sequential Likelihood-Free Inference via Conformal E-Values](https://arxiv.org/abs/2610.13855), 2026 | A nearby approach to anytime simulation-based inference. Our final test covers one prespecified rule with a finite cap. It does not produce a confidence sequence. |

## 3. Ideas and evidence

The search included the exact title and forum ID, LUMOS covariance and counterexamples, noisy covariates, autocorrelated trajectories, equivariant phase estimation, sequential simulation inference and sensor calibration. A [Reddit discussion on experience replay](https://www.reddit.com/r/reinforcementlearning/comments/kaz9an) offered a low-weight intuition about correlated samples. It was not evidence for a theorem. Shuffling a rollout would leave the count of independent latent draws unchanged in the binary example. The direct likelihood argument carries the claim.

The most specific candidates for an original contribution are the full-rank construction against the stated horizon dependence, the corresponding projection argument, and the equal-cost test of an invariant stopping rule in this transfer setting. None of the records checked established the same combination. The expanded search and review check are documented in the [priority audit](review.md). Independent human scrutiny remains outstanding. The project does not establish a generally optimal stopping rule or a universal improvement over LUMOS.
