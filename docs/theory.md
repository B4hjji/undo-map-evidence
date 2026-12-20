# When do more frames help an undo map?

**Working mathematical note.** The interpretation below is for arXiv:2611.23081v1, [§§2–3.3 and Appendix B](https://arxiv.org/pdf/2611.23081v1). Three AI referees reviewed the argument. External human review remains open. The learner sees target features and actions during adaptation. It cannot query target rewards, use privileged state labels, align random seeds across domains or change the reset distribution. The source is fully known. Evaluation uses a frozen feature policy indexed by time, as in the paper. No evaluation reward can influence a later action. If this changes, one reward reveals the persistent state through $z=a(2R+1)$. Access to paired states or a generative oracle for chosen target states changes the experiment.

## 1. A full-rank example with one independent draw per episode

Take even horizon $H$, actions $a\in\{-1,1\}$ and a persistent state $z\in\{-1,1\}$ drawn at reset with $\Pr(z=1)=(1+b)/2$ for $0<b<1$. Neither action changes the state. The reward is $(az-1)/2$. Correct actions yield zero and mistakes cost one. The optimal future value is always zero, so the same linear representation of $Q^\star$ works at every time.

The source observes $z$. In target world $s\in\{-1,1\}$ it observes $y=sz$. Both targets have identical latent dynamics and rewards. Set

$$
\phi_S(z,a)=\frac{(1,az)^\top}{\sqrt{2}},\qquad
\phi_T(z,a)=\frac{(1,ay)^\top}{\sqrt{2}},\qquad
U_s=\operatorname{diag}(1,s),\qquad
\theta_S=\frac{(-1,1)^\top}{\sqrt{2}}.
$$

Feature norms, row norms and parameter norm are one. The map is orthogonal and exact. Both actions' features can be computed from the observation. For any fixed balanced probe sequence the target expected feature at time $t$ is $(1,a_tsb)^\top/\sqrt{2}$. Its uncentred second moment across time, the matrix used in Theorem 3.6, is

$$
\Sigma=\operatorname{diag}(1,b^2)/2.
$$

The source mean oracle simply substitutes $s=1$. Thus $\lambda_{\min}=b^2/2>0$ is constant as $H$ grows. The expected features span two dimensions even though the observations in an episode convey just one random bit.

### Exact minimax testing error

Each episode reveals one sample $y$. Repetition and action choices add no evidence about $s$. With $n$ independent episodes, the log likelihood ratio in favour of $s=1$ is $(2J-n)\log((1+b)/(1-b))$, where $J$ counts positive samples. Equal-prior optimal testing therefore takes a majority vote with a fair coin on ties. The two conditional errors are equal by reflection. The equal-prior Bayes lower bound is attained in the worst world, so this rule is minimax. Its error is

$$
p_n(b)=\Pr(J<n/2)+\tfrac12\Pr(J=n/2),\quad J\sim\mathrm{Binomial}(n,(1+b)/2).
$$

A policy using the inferred sign loses $H$ when wrong and zero otherwise. Its expected loss is $H p_n(b)$. This expected loss formula refers to the sign rule. A separate argument handles general output policies.

### Why the high-probability policy claim needs another condition

Given the fitted policy, evaluate its expected count of positive actions on the constant observed path $y=+1$. Decode the world as positive if this count exceeds $H/2$, negative otherwise. The count can be computed from the policy without knowing $s$. For a fixed feature policy, neither hidden rewards nor the latent state enter this calculation. Whichever world is true, a decoding mistake means expected loss at least $H/2$ at the reachable state $z=s$. The sup norm covers that state. Hence for every learner, in at least one world,

$$
\Pr_{\rm training}\!\left(\|V^\star-V^{\hat\pi}\|_\infty\ge H/2\right)\ge p_n(b).
$$

Set $n=8$, $b=1/4$ and $\delta=0.1$. Then $p_8=0.24302101135$ and $\lambda_{\min}=1/32$. The sample threshold $6\log(3d_Td_S/\delta)/(H\lambda_{\min})$ is met for even $H\ge116$. At fixed dimensions, bias, confidence and trajectory count, the displayed bound in Theorem 3.6 grows like $\sqrt H$ up to logarithms. Eventually it is below $H/2$. Thus **no uniform bound with that dependence can hold under this observation protocol and just the displayed assumptions**. The contradiction is asymptotic. The unknown constants preclude claiming a violation specifically at 128 frames.

If a joint large-sample limit is preferred, take $b=1/(4\sqrt n)$, $H=2n^2$. The KL divergence between the two training laws is $nb\log((1+b)/(1-b))\le 2nb^2/(1-b)\le1/6$. Pinsker's inequality gives equal-prior error at least $(1-\sqrt{1/12})/2$. Here $n\lambda_{\min}=1/32$ and the same sublinear-vs-linear separation holds.

Changing to $K$ independent, equal-length blocks per episode, with known refresh times and states constant within blocks, leaves every per-time mean unchanged. A clock in the latent state implements those refreshes. The sign test now has $nK$ samples. The two endpoints $K=1$ and $K=H$ already give time-homogeneous examples. Intermediate blocks are a controlled interpolation.

## 2. Two distinct regression issues

[Hsu, Kakade and Zhang, §2.3](https://www.cs.columbia.edu/~djhsu/papers/ridge-focm.pdf) set up independent sample pairs for random-design regression. Appendix B of the BU preprint uses a regression argument in the proof of Lemma B.2. Independence across episodes does not give independence within episodes. Even perfect mean estimation on the source side leaves this problem.

There is a second issue if one regresses the expected source feature on individual random target rows. Write $X$ for a target row as a column vector, $m_t=E[X\mid t]$, and $C=E_t\operatorname{Cov}(X\mid t)$. With uniform time weighting, the population least-squares solution is

$$
U_{\rm pooled}=U_\star\Sigma(\Sigma+C)^{-1}.
$$

This follows from $E[(U_\star m_t)X^\top]=U_\star\Sigma$ and $E[XX^\top]=\Sigma+C$. In the binary example the second diagonal coefficient is $sb^2$ instead of $s$. This shrinkage preserves its sign. It is evidence of estimation bias, **not** the policy lower bound above. Matching averages over trajectories, as in the practical moment objective, avoids this particular population regression interpretation. The testing lower bound covers either estimator.

## 3. A sufficient condition and an alternative estimator

Let $M\in\mathbb R^{d_T\times H}$ contain the target means and $S=U_\star M$ the known source means. Assume full row rank for $M$, $\lambda=\lambda_{\min}(MM^\top/H)>0$, and a known orthonormal matrix $B\in\mathbb R^{H\times r}$ whose column span contains the row space of $M$. This choice must be independent of the fitted target sample. When $U_\star$ is injective, the row space of $S$ works. In general this is extra information. Taking $B=I$ always works but can be loose.

For the control guarantee, assume $Q^\star_{T,t}(x,a)=\theta_S^\top U_\star\phi_{T,t}(x,a)$ at every time, state and action. A mapping between means alone is insufficient. For instance, substitute an independent sign with the same bias for the source sign at the target sensor. The means are unchanged but acting on the new sign loses $(1-b^2)H/2$ on average. See the [second referee report](referee-theory.md#4-projected-estimator-and-its-assumptions).

Suppose $n$ independent copies of one trajectory law each consist of independent blocks with fixed boundaries and length at most $L$, with arbitrary dependence within a block. Target feature norms are bounded by one. Define the mean observation matrix $\widehat M$, the projected design $D=\widehat M B$, and

$$
\widehat U=(SB)D^\dagger,\qquad
\eta=\sqrt{\frac{rL}{nH}}\left(1+\sqrt{2\log(r/\delta)}\right).
$$

If $\eta<\sqrt\lambda$, then with probability at least $1-\delta$,

$$
\|\widehat U-U_\star\|_{\rm op}
 \le \|U_\star\|_{\rm op}\frac{\eta}{\sqrt\lambda-\eta},
\qquad
\|V^\star-V^{\hat\pi}\|_\infty
 \le 2H\|\theta_S\|_2\|U_\star\|_{\rm op}\frac{\eta}{\sqrt\lambda-\eta}.
$$

**Proof.** For each unit column $v$ of $B$, write $(\widehat M-M)v$ as a sum over independent episode-block pairs. The squared norm in expectation is at most $\sum_g(\sum_{t\in g}|v_t|)^2/n\le L/n$ by centring, independence and Cauchy–Schwarz. Replacing one block changes the norm by at most $2\sum_{t\in g}|v_t|/n$. The sum of squared change bounds is at most $4L/n$. McDiarmid's inequality and a union bound over columns give $\|(\widehat M-M)B\|_F\le\sqrt H\,\eta$. The least singular value of $MB$ is $\sqrt{H\lambda}$ because projection preserves the rows. The perturbation bound gives $\sigma_{\min}(D)\ge\sqrt H(\sqrt\lambda-\eta)$. Thus $DD^\dagger=I$. Subtract $U_\star DD^\dagger$ from the estimate and use the operator norm of the pseudoinverse. Finally the uniform action-value error is at most $\|\theta_S\|_2\|\widehat U-U_\star\|_{\rm op}$. The greedy action costs at most twice this per step. Summing over the horizon proves the second bound.

For fixed $r$ and sufficiently small $\eta$, the value bound scales with $H/\sqrt{nK}$ up to the displayed factors when $L=H/K$. It recovers a square-root horizon dependence for independent frames and allows linear dependence for arbitrary trajectories. This is a sufficient bound for [a different estimator](../experiments/projected.py). It does not establish optimal constants, a general mixing-time result or a guarantee for the neural controller.

## 4. What could change this interpretation?

Check whether the authors intended a fresh independent rollout for each time coordinate, access to paired source and target states, or uniform restrictions on temporal dependence. Either of the first two would change the effective data available. The counterexample concerns a theoretical rate. It says nothing about the validity of the authors' reported benchmark scores. See the [source notes](sources.md) for related work and review limitations.


## 5. Results added during internal review

The [revised manuscript](../Reset-evidence.pdf) gives the exact minimax tail for both losses in §2.1. At the threshold the weak inequality matters. Uniform random actions achieve worst-state loss exactly $H/2$. Section 2b separates the individual-row and timewise-mean fits. In the persistent case both fail on a strict majority against the truth, with probability $2305341/16777216$ in either world. The second construction gives a policy failure even with independent frames. It applies to those two ordinary regressions. A policy that knows the sensor encoding can solve that example directly.

See [the proof referee](referee-proof.md) for the alternative growing-sample limit and random probes. The [theory referee](referee-theory.md) also constructs a failure of the entrywise maximum norm conversion for an arbitrary supplied estimate. That example alone says nothing about which estimates a fitted algorithm produces. The projected guarantee uses the operator norm throughout. Reproduce these checks with `python experiments/test_referees.py -v`.
