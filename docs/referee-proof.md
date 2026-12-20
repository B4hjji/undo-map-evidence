# Internal mathematical review of the two-state counterexample

**Verdict.** Proposition 1 and the reset-distribution argument survive the attempts below. The claim depends on the data a learner receives and the policy it returns. The manuscript should specify both before stating the result. I found a strategy that defeats a broader claim allowing rewards to influence deployment.

I reviewed the mathematical argument in [the draft](../paper.typ) and [the theory note](theory.md) at commit `ced198f` against Mahajan, Pacchiano and Zhang, [*Learning to Undo*, arXiv:2611.23081v1](https://arxiv.org/pdf/2611.23081v1), especially §2 on page 3, Algorithm 1 on page 4, §3.3 on pages 6–7 and Appendix B on pages 12–13. This is an independent AI review of the proof. It establishes neither publication priority nor external peer review.

## 1. The strongest objection concerns what the agent sees

If a deployed agent gets to use its first reward, it can try action $+1$, recover $z=2r+1$ and use $a=z$ from then on. Even without training its total loss is at most one. This defeats both linear lower bounds for large horizons. Section 2 defines a policy as a sequence of action distributions indexed by the current features, and §3.3 evaluates a fitted greedy policy. Neither policy uses reward feedback. The phrase “during adaptation” alone leaves the issue open.

State the experiment explicitly. One learner works in both worlds. It may know $b$, both candidate models, the complete source and its expected-feature oracle. The fixed unknown sign $s$ is shared across $n$ independent target resets and evaluation. The learner receives only target readings and actions. Its private randomness is independent of the world and resets. It returns a frozen sequence of policies $\pi_t(a\mid y)$. Training randomness belongs in the outer probability. The value function averages over actions sampled by the fitted policy.

A target feature table indexed by *known source latent labels*, a paired simulator seed or even one chosen target reset at $z=+1$ would identify the orientation. These experiments fall outside that statement. By contrast, both action features computed from the same reading give no additional evidence. Conditional on the vector of reset signs, all further observations, source queries and adaptive choices can be generated with world-independent randomness.

## 2. Checks on the original assumptions

The state map in §2 is $y\mapsto sy$. Its action-feature version in §3.3 is $\operatorname{diag}(1,s)$. Features reveal the target reading given the action. The state persists under either action and the reward lies in $\{-1,0\}$. At every remaining horizon the optimal continuation earns zero, so the stated parameter represents $Q^\star$ exactly, even at the last step. Both row norms and the parameter norm equal one, and $2\le H$.

With a balanced probe the uncentred moment of the time-indexed means is $\operatorname{diag}(1,b^2)/2$. The centred covariance would be singular. Theorem 3.6 uses the former. The expected-feature oracle only returns source means, so it cannot identify the target sign.

Algorithm 1 draws random probes and may collect new data on each iteration. Theorem 3.6 analyses $n$ trajectories under one sequence. Even if a random sequence were required, let $m$ be its mean action. The Gram matrix has diagonal $(1,b^2)/2$ and off-diagonal $sbm/2$. On $|m|\le1/2$, its minimum eigenvalue is at least its determinant divided by its trace, hence at least $3b^2/[8(1+b^2)]$. For independent fair actions this event has probability at least $1-2e^{-H/8}$. Conditional on a probe, the equal-prior testing error remains $p_n$. Averaging gives a joint error on well-conditioned probes of at least $(1-2e^{-H/8})p_n$ in some world. This argument treats the population Gram matrix as a quantity in the theorem. Giving the learner its exact off-diagonal entry for an unbalanced probe would disclose the sign. Count every independent training reset if the experiment uses multiple iterations.

## 3. Exact tail probabilities and the role of ties

For any fixed training output, let $q_t(y)$ be its probability of taking action $+1$. At the reachable state with reading $+1$, the losses in the two worlds are $H-\sum_t q_t(+1)$ and $\sum_t q_t(+1)$. A decoder choosing the smaller of these losses incurs a testing error only when the true loss is at least $H/2$.

For the reset loss, each reading has probability at least $(1-b)/2$ in each world. At a fixed reading the error probabilities sum to one. Summing over readings and times gives $L_++L_-\ge(1-b)H$. A decoder can compute both hypothetical losses without knowing which world is true. Choosing the smaller makes any testing error imply true loss at least $(1-b)H/2$.

Both reductions are sharp. Write $R(t)=\inf_A\max_s\Pr_s(L_s(A)\ge t)$ for the minimax tail over randomized learners. For worst-state loss set $c=H/2$. For reset loss set $c=(1-b)H/2$. In either case,

$$
 R(t)=p_n\quad(0<t\le c),\qquad R(t)=0\quad(t>c).
$$

The likelihood ratio increases with the number of positive resets. Fair-tie majority attains equal error $p_n$ in both worlds and is optimal under the uniform prior. Using that estimated sign on every reading loses either zero or $H$, proving attainability up to $c$. Above $c$, uniform action probabilities give worst-state loss exactly $H/2$. Always taking action $+1$ gives reset loss exactly $(1-b)H/2$. These policies also disprove a strict “greater than” version at the threshold.

The worst world can depend on the learner and horizon. No universal bad sign is required. The two decoders need not select the same bad world.

## 4. Direct least-squares check and independent arithmetic

Let $\bar y$ average the $n$ reset signs. Regressing the exact source means on all individual target feature rows under a balanced probe gives empirical predictor moment $I/2$ and response–predictor moment $\operatorname{diag}(1,b\bar y)/2$. The unconstrained fit is $\operatorname{diag}(1,b\bar y)$. Its second-row error in the stated design norm is

$$
 \frac{b}{\sqrt 2}|s-b\bar y|\ge \frac{b(1-b)}{\sqrt 2}.
$$

Under this reading, Lemma B.2 fails even at fixed even $H$ as $n$ grows. Regressing instead on per-time empirical target means gives $\operatorname{diag}(1,b/\bar y)$ when $\bar y\ne0$. The two estimators differ, yet both lose $H$ on $s\bar y<0$. This calculation concerns the two unconstrained linear fits. It gives no numerical prediction for the practical neural optimizer.

I independently enumerated all sign strings for $n=1,\ldots,9$ with exact rational weights $\prod_i [(4+s y_i)/8]$. For each string I summed half the smaller likelihood to get the testing error. I separately minimized the joint training-and-evaluation loss over the four deterministic one-step action tables before summing over training strings. For $n=8$ and $b=1/4$ the checks give

| Quantity | Exact value | Approximation |
| --- | ---: | ---: |
| Fair-tie testing error | 127413/524288 | 24.3021% |
| Strict majority against truth, either world | 2305341/16777216 | 13.7409% |
| Optimal equal-prior reset loss per step | 14536989/67108864 | 21.6618% |

The last line equals $p_9$. The first evaluation reading provides a ninth sample for choosing the correct action. Subsequent copies add no evidence. This expectation differs from the tail probability over fitted policies.

## 5. How much of the horizon claim fails?

Substitution gives $H\ge24\log(120)\approx114.90$, hence even $H\ge116$. This checks the sample condition only. Unknown constants cannot establish a specific violating horizon. The contradiction requires the usual uniform interpretation of the displayed rate, with at most logarithmic factors hidden in the varying parameters.

To test an objection that $n$ must also grow, keep $b=1/4$ and take $H=2^n$ and $\delta=(3/8)^n/2$. The event that all reset signs point the wrong way has probability $(3/8)^n$, so $p_n\ge2\delta$. The minimum eigenvalue stays $1/32$. The sample condition holds eventually, and $\log(1/\delta)=O(n)=O(\log H)$. The proposed upper bound is then $O(\sqrt H)$ times polylogarithmic factors, still $o(H)$. This variant requires uniformity in confidence. The fixed-confidence example in the manuscript already addresses the stated “for all n” claim.

A separate nonuniform result with constants allowed to depend arbitrarily on the horizon would evade the comparison. The argument concerns the advertised horizon dependence under the specified data protocol. It leaves benchmark returns and protocols with fresh independent draws at each time outside its conclusion.
