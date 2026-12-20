# Independent mathematical review

Internal AI referee report on the working draft of *How many resets does an undo map need?* I examined the original draft, the supplementary theory note and [Mahajan, Pacchiano and Zhang, arXiv:2611.23081v1](https://arxiv.org/pdf/2611.23081v1), especially §3.3, Theorem 3.6 and Appendix B, pp. 12–13. This report concerns mathematical validity. It does not establish priority.

**Verdict.** I could not disprove the persistent-sign lower bound for a frozen feature policy and unpaired rollouts. The draft needs two explicit assumptions. The control step in Proposition 2 needs pointwise action-value transfer. Proposition 1 needs the policy to operate without reward feedback at evaluation. A separate example below shows why merely making frames independent can leave the least-squares algorithm inconsistent for control.

## 1. Can the learner recover the sign another way?

I treated the learner as knowing the source dynamics, optimal parameter, bias, both candidate transformations and every source expectation. Under either orientation the learner can compute the features of both actions from the same reading. Actions cannot affect the latent state. Thus all this information leaves the target experiment equivalent to observing one sign per reset. The source oracle supplies no labels for the sampled target states. A target feature table indexed by named source states, shared simulator seeds or a reward observation would break this equivalence. For example, a single action and its reward determine the true sign through $z=a(2R+1)$, so allowing evaluation feedback limits the loss to at most one step.

For a fixed fitted policy, simulate the constant reading $+1$ without rewards and count positive actions in expectation over policy randomness. If this count exceeds $H/2$, decode the positive orientation. Otherwise decode the negative orientation. On a decoding error, the start state $z=s$ incurs expected loss at least $H/2$. Both candidate states have strictly positive mass. For each learner and horizon at least one orientation therefore has training failure probability at least the Bayes testing error. The worse orientation may depend on the learner and horizon. This is enough to disprove a uniform rate.

At $b=1/4$, I recalculated the exact eight- and nine-draw errors as $127413/524288$ and $14536989/67108864$. The latter accounts for one new reading at evaluation. The alternative proof using the initial distribution also works, since at each fixed reading the complementary action mistakes across the two worlds carry at least the smaller of the two reading probabilities.

The displayed sample threshold in Theorem 3.6 requires $H\ge24\log(120)$ at the chosen parameters. The first even horizon is 116. The rate contradiction uses arbitrarily large even horizons and fixed $n=8$. An unspecified constant precludes locating the first actual violation. This reading takes the theorem's displayed quantifier over all eligible sample sizes seriously.

## 2. Independent frames can still give the wrong policy

This is a separate, estimator-specific counterexample. It targets unconstrained least squares with no additional intercept, using exact source means as responses. It also covers averaging the target features across a fixed number of independent episodes at each time before fitting. It does not cover every implementation of moment matching.

Draw $z$ independently at every time, with $P(z=+1)=3/4$. Both actions leave the next draw unchanged. Set $R=-\mathbf 1\{a\ne z\}/2$, $c_+=-1/4$, $c_-=-1/2$. Let the target read $y=-z$ and use

$$
\phi_S=(R,c_a)^\top,\qquad
\phi_T=(\mathbf 1\{a=y\}/2,c_a)^\top,\qquad
U_*=\operatorname{diag}(-1,1),\qquad
\theta_S=(1,0)^\top.
$$

The first source coordinate is a deterministic function of the state and action. No reward query enters the target features. The map is exact, all required norms are at most one, and optimal future reward is zero. Each feature pair reveals the local state given the action. A balanced alternating probe gives target means $(1/8,-1/4)^\top$ and $(3/8,-1/2)^\top$. The uncentred design and the average conditional covariance are

$$
\Sigma=\frac1{64}\begin{pmatrix}5&-7\\-7&10\end{pmatrix},\qquad
C=\frac1{64}\begin{pmatrix}3&0\\0&0\end{pmatrix}.
$$

The determinant of $\Sigma$ is $1/4096$. For a feature averaged over $k$ independent samples at each time, the target second moment is $\Sigma+C/k$ and the source-target cross moment is $U_*\Sigma$. The first row of $U_*\Sigma(\Sigma+C/k)^{-1}$ equals $(-k,21)/(k+30)$. Pooled individual rows correspond to $k=1$, even when many trajectories are pooled. Timewise averages across all trajectories correspond to $k=n$.

At $z=-1$ the fitted score for action $+1$ exceeds the score for $-1$ by $(21-2k)/(4(k+30))$. At $z=+1$ that gap is $(21+2k)/(4(k+30))$. For $k\le10$ both are strictly positive. The policy always chooses $+1$ and loses $H/8$ in expectation under the reset distribution. With fixed $n=8$ and growing even $H$, the empirical second moments converge almost surely by the strong law on the odd and even subsequences. Since inversion is continuous at the nonsingular limit, both score gaps are eventually positive with probability tending to one. This gives linear loss even under independent frames. The projected estimator in Proposition 2 avoids this calculation by projecting before inversion.

I checked the algebra independently by summing over the binomial counts of nonzero target first coordinates for each action, using rational arithmetic. At $k=1,2,8,10,11$ the respective gaps at $z=-1$ were $19/124,17/128,5/152,1/160,-1/164$. The last value verifies the change of sign. This is an existence result for these regression procedures. Other algorithms can learn the map.

## 3. Hidden refreshes and reset costs

The one-step transition to $j$ from $i$ is $(1-r)\mathbf 1\{i=j\}+r(1+sbj)/2$. On the common support the log ratio increment is $C(i+j)+A(j-i)$ in the manuscript's notation. Summing gives the stated endpoint formula, including a single observation when $H=1$. At $r=0$ paths containing a switch are impossible under both hypotheses. With hidden refreshes the first and last readings have greater weight than interior readings for $0<r<1$ and $H>2$. This calculation assumes known $b,r$ and concerns testing orientations from complete paths.

I directly enumerated every binary path of length 1 through 9 at biases $0.01,0.25,0.91$ and refresh rates $0,1/16,1/4,1/2,1$. I multiplied rational transition probabilities without calling the repository's dynamic program. Across 135 parameter settings and 12,318 supported paths, the largest absolute discrepancies in the log ratio and affinity were below $4\times10^{-15}$ and $10^{-14}$ respectively. Both testing inequalities held in all 135 settings. The row sum of the transition affinity matrix gives the claimed $v$. The expansion of $-\log v$ starts at $b^2r/[2(2-r)]$, in agreement with the draft.

The cost crossover is $\log u/\log v=7.11126855$ at $b=r=1/4$. The finite-sample distinction matters even for orientation testing. With first observation cost 7 and total cost 16, exact enumeration gives the following comparison.

| Paths × length | Affinity | Equal-prior testing error |
|---|---:|---:|
| 2 × 2 | 0.92903018 | 369/1024 ≈ 36.04% |
| 1 × 10 | 0.92949938 | 1507474425789/4398046511104 ≈ 34.28% |

The shorter paths give lower affinity and higher error. Keep the criterion narrowly labelled. The threshold does not solve finite-budget testing or control.

## 4. Projected estimator and its assumptions

The perturbation bound is correct for independent copies of the same trajectory law and an independent orthonormal basis containing the row space of $M$. Conditioning on an independent basis is valid if the containment holds almost surely. The bound follows from the expected squared Frobenius norm, Markov's inequality and the smallest singular value. The independent-block argument in the supplementary note has the stated constants for fixed independent blocks.

**Required clarification.** The equality $S=U_*M$ of expected features alone cannot transfer a policy. Require $Q^*_{T,t}(x,a)=\theta_S^\top U_*\phi_{T,t}(x,a)$ pointwise for all states, actions and times. For a counterexample to the weaker reading, let the state include two independent persistent signs $z,w$ with the same positive bias $b$. The reward uses $z$. Give the source features $(1,az)/\sqrt2$ and the target features $(1,aw)/\sqrt2$. Their means agree and the design has full rank. Even perfect recovery of the identity on the means produces the action $w$, which loses $(1-b^2)H/2$ against full state control. Even a constant positive action does better. The original source paper's pointwise transformation assumption excludes this example. Carry that assumption into both versions of the repair.

For the refresh chain the exact covariance is $G_{ij}=(1-b^2)a_i a_j(1-r)^{|i-j|}/2$, since a single independent refresh erases the previous correlation. With the balanced constant and action basis, $\tau_B=(1-b^2)H/2$ under persistence and $\tau_B=1-b^2$ under independent frames. At $b=1/4,\delta=0.1$ the strict conditioning requirement becomes $n>150$ and $nH>300$ respectively. This explains why the bound gives no guarantee in the eight-reset persistent example.

On a balanced probe the projected design, up to common scale, has rows $(1,0)$ and $(\overline{ay},\bar y)$. The nonsingular fit has second row $(-b\overline{ay}/\bar y,b/\bar y)$. Its first coefficient cancels between actions. The second gives exactly the majority decision. At zero mean the pseudoinverse gives tied action scores. Specify separately how ties are resolved in experiments.

## 5. Additional issue in the source proof

Appendix B, Lemma B.1, uses an entrywise maximum norm to control a bilinear form. A general valid bound is $\|\theta_S\|_2\|\widehat U-U_*\|_{\rm op}$ for unit target features. The entrywise maximum alone does not bound this expression.

For example, take a single state, $v=(1,1,1,1)^\top/2$, features $(1,\pm v)^\top/\sqrt2$, parameter $(-1,v)^\top/\sqrt2$, and $U_*=I$. Let rewards equal the source scores, so the optimal value is zero. For $\widehat U=\operatorname{diag}(1,I-1.1vv^\top)$ the wrong action wins and loses $H$, while twice the horizon times the maximum entrywise error is $0.55H$. Adding actions $(1,w_j)^\top/\sqrt2$ for an orthonormal basis of $v^\perp$ makes the design full rank without changing the winner. This challenges the deterministic norm conversion only. It does not show this particular estimate is generated by the source algorithm.
