# Proof audit and priority search

Checked 20 December 2026. This is an internal reproducibility and prior-art audit. A second human reader has not examined the proof. The sources establish several precedents and leave the priority of the specific two-state construction open.

## 1. What changed after the first investigation?

The [arXiv submission history](https://arxiv.org/abs/2611.23081) still listed only v1, dated 17 November 2026. I retrieved the PDF again. Its SHA-256 matched the copy identified in [the original notes](sources.md). The [authors' code repository](https://github.com/MridulMahajan44/neurips2026-learning-to-undo) still contained only a README when checked.

I located an earlier [ICLR 2026 submission](https://openreview.net/forum?id=3kTb7Iortf) through the [archived ICLR dataset](https://huggingface.co/datasets/davidheineman/iclr-2026). A [public dataset search](https://datasets-server.huggingface.co/search?dataset=davidheineman%2Ficlr-2026&config=default&split=main&query=undo&length=100) returned the matching title in the main split at row 18436, submission 21846. Four archived reviews have summaries, strengths and weaknesses. The free-text review fields were empty. These reviews concern the earlier submission. They cannot establish what the NeurIPS reviewers said.

| Earlier review ID | Relevant point in the archived weaknesses |
|---|---|
| j4pv4i41ef | Whether the learner can tell that the transformation assumption holds |
| wRBGEcA7nZ | Choice of action sequences, baselines and the scope of the linear theory |
| fW94ID1SzE | Narrow shared dynamics assumption, ablations and reproducibility |
| rs70kaHTej | Identifiability from statistics, action dependence and the comparison with previous sample bounds |

The last review rules out claiming that we were first to question identifiability. None of the four inspected weakness fields gave the persistent two-state example or the argument against the horizon rate. The distinction matters. Our parameter is identifiable from population means when the bias is positive. The problem is the amount of new information per realised trajectory.

The [NeurIPS forum](https://openreview.net/forum?id=pKncWGhXfk) is listed by the [poster index](https://jalammar.github.io/neurips_2026/p/149546/). The [workshop submission](https://openreview.net/forum?id=Rw9HgrdNxX) is a different record, listed on the [PTA programme](https://ptaworkshop.github.io/accepted-papers.html). The public forum loaded in a browser after automatic verification. I inspected the decision, meta-review, three official reviews (RKqb, xqKP and b92d) and public exchanges for overlapping objections. In the [response to xqKP, item 2](https://openreview.net/forum?id=pKncWGhXfk&noteId=V4en58WIrp), the authors specify independent rollouts with unpaired initial states drawn from each environment. This supports the reset interpretation. It supplies no independence assumption for successive measurements within an episode. In items 8–10 they discuss the regression proof. The reviewer subsequently flags variance under stochastic dynamics, and the authors acknowledge that variability can require more data. Reviewer b92d discusses calibration errors and correlated observation noise. RKqb's exchange addresses sample allocation. The area chair judged the responses sufficient for acceptance. I found no full-rank persistent-sign construction or explicit lower bound contradicting the stated horizon rate in the visible discussion. This is an assessment of what was visible, not a claim about unpublished correspondence. The [OpenAlex record](https://openalex.org/W7236076240) returned zero linked citations at retrieval, but its update date was 25 November 2026. That snapshot cannot rule out subsequent work. A Semantic Scholar query was rate-limited.

## 2. Scope of the search

I searched by title, author, arXiv identifier, submission IDs and combinations of “LUMOS”, “counterexample”, “erratum”, “random design”, “temporal dependence”, “state transformation”, “undo map”, “sample complexity”, “identifiability” and “lower bound”. I also looked for related Markov testing, sequential calibration, prior trajectory regression, earlier versions, code and indexed discussions. Searches included web and scholarly records, OpenAlex, OpenReview records, GitHub and archived conference reviews. Neither the absence of a search hit nor a citation count is a novelty test.

| Prior result | Scope of any new claim |
|---|---|
| [Gupta et al. (2022)](https://arxiv.org/abs/2211.14469) develop undo maps and trajectory matching. | Reusing a policy after observation alignment is established. |
| [Tu, Frostig and Soltanolkotabi (2024)](https://jmlr.org/papers/v25/23-1145.html), introduction and Theorems 1.1–1.2, distinguish trajectories from independent examples. | Correlation reducing effective information is established. Their regression assumptions matter. Their results do not make every dependent regression fail. |
| [Hsu, Kakade and Zhang (2014)](https://www.cs.columbia.edu/~djhsu/papers/ridge-focm.pdf), §2.3, set up independent copies. | Applying a regression result requires matching its sampling and noise assumptions. The counterexample avoids relying on a speculative reading of the fitting code. |
| [Daskalakis, Dikkala and Gravin (2018)](https://proceedings.mlr.press/v75/daskalakis18a/daskalakis18a.pdf), Lemma 5 on p. 8, reproduces Kazakos's Markov affinity identity. | The transfer-specific sign model and its cost calculation use this identity. No new general Markov-testing theorem is claimed. |
| [Angelopoulos et al. (2021)](https://arxiv.org/abs/2110.01052) study finite-sample risk calibration. | The evidence here concerns a particular stopping rule and estimator at matched cost. |
| [Grey-box fitting](https://www.mathworks.com/help/ident/ug/estimating-coefficients-of-odes-to-fit-given-solution.html) is an existing system-identification technique. | The four-reset sensor study is an empirical application. It does not establish a new numerical optimisation algorithm. |

**Most defensible contribution.** The combination of a bounded linear optimal action value, an exact orthogonal undo map, full-rank timewise means and only one informative sign per episode directly tests the specific horizon claim in [Theorem 3.6](https://arxiv.org/pdf/2611.23081#page=7). No matching counterexample was found in the accessible material. No claim of worldwide priority follows.

## 3. Attempts to invalidate the construction

1. **Full rank.** Actions enter the feature, so a balanced probe spans both dimensions even in a two-state chain. The design uses outer products of expected vectors. Replacing it with a centred covariance would change the assumption. The audit checks balanced and 3-to-1 probes.
2. **Linear optimal values.** Future optimal value is zero for every remaining horizon. The fixed parameter is therefore valid for every step. Features, rows and the parameter vector all have norm one.
3. **Randomisation and average value.** An alternative proof lower-bounds the sum of losses across worlds at each observable sign. It covers stochastic feature policies under the true starting distribution. The per-step equal-prior Bayes loss is 21.6618%. It differs from the 24.3021% orientation decision error.
4. **Which observations count?** The learner sees features and actions only. Free paired states, target rewards during fitting, a revealed map, or fresh independent states for every coordinate invalidate the reduction. Evaluating policies that adapt from rewards during deployment is a different decision problem.
5. **Small sample objection.** The first example holds trajectory count fixed. The supplementary [large-sample construction](theory.md) lets both sample count and horizon diverge while keeping the product of sample count and minimum eigenvalue constant.
6. **Fitting ambiguity.** No estimator can improve the two-world minimax testing error. Shrinkage in a pooled regression is a separate issue. The practical LUMOS loss need not implement that regression.
7. **Independent calculations.** [audit.py](../experiments/audit.py) has no local or third-party imports. It enumerates the sign likelihoods and policy tables with rational arithmetic. It also checks the earlier bound table from counts by solving the dual envelope instead of enumerating budget mixtures. This validates the arithmetic, not the integrity of the raw counts. A clean re-run separately checks those counts.

## 4. Reproduction record and costs

The clean checkout at revision 7641c0b used a newly installed Python 3.12.4 environment, the pinned packages and no GPU. All 16 tests passed and the full experiment script took about 78 seconds after installation. The second checkout had no changed tracked results. This is a reproducibility check on the same computer.

Each Pendulum calibration reset uses 15 transitions. The five new sensor probes each fit on 8,192 source paths, 32,768 weight-training paths and 32,768 threshold-tuning paths. The rejection experiment adds 12,288 classifier paths and 8,192 cutoff paths per probe. The adaptive controller spent an average of 28.13 target transitions under matched noise. The detector version spent 60.43. The simulator fits use 60 transitions each plus offline numerical simulation. The fixed network used as a comparator in that study trains on 40,960 source paths per schedule. Source policy planning and held-out evaluation are additional costs. No reported deployment cost counts unused simulated suffixes as observations available to the decision rule.

This section records the initial local checks. The original preprint, third-party review data and virtual environments are excluded from the archive. These checks preceded the public code snapshot.
