#set document(
  title: "How many resets does an undo map need? Temporal dependence and reward-free sensor calibration",
  keywords: ("transfer reinforcement learning", "undo maps", "temporal dependence", "sensor calibration"),
)
#set page(
  paper: "us-letter",
  margin: (x: 1.14in, top: 1.04in, bottom: 1in),
  numbering: "1",
  number-align: center,
  header: context if counter(page).get().first() > 1 {
    set text(size: 9pt)
    [#emph[How many resets does an undo map need?] #h(1fr) #smallcaps[Working paper]]
    v(-2pt)
    line(length: 100%, stroke: 0.4pt)
  },
)
#set text(font: "Libertinus Serif", size: 10.9pt, lang: "en", region: "GB", fill: black)
#set par(justify: true, leading: 0.46em, spacing: 0.72em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 14pt, weight: "bold")
#show heading.where(level: 2): set text(size: 11.7pt, weight: "bold")
#show heading.where(level: 1): set block(above: 1.35em, below: 0.72em)
#show heading.where(level: 2): set block(above: 1.04em, below: 0.55em)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set block(above: 0.65em, below: 0.65em)
#show raw: set text(size: 9pt)
#let small(body) = text(size: 9.5pt, body)
#let reference(n, body) = block(breakable: false, above: 8pt, below: 8pt, grid(
  columns: (23pt, 1fr), [#text("[" + str(n) + "]")], body,
))
#let plot(n, file, caption) = block(breakable: false, above: 11pt, below: 11pt, [
  #align(center, image(file, width: 96%))
  #v(1pt)
  #small[*Figure #n.* #caption]
])
#let tab(n, title, notes, cols, ..cells) = block(breakable: false, above: 11pt, below: 11pt, [
  #align(center)[#small[*Table #n.* #title]]
  #set text(size: 9.7pt)
  #set par(justify: false)
  #table(
    columns: cols,
    align: (x, y) => if x == 0 {left} else {right},
    stroke: none,
    inset: (x: 4pt, y: 3pt),
    table.hline(stroke: 0.85pt),
    table.header(..cells.pos().slice(0, cols.len()).map(c => strong(c))),
    table.hline(stroke: 0.45pt),
    ..cells.pos().slice(cols.len()),
    table.hline(stroke: 0.85pt),
  )
  #set par(justify: true)
  #text(size: 9.2pt, notes)
])

#align(center)[
  #v(5pt)
  #text(size: 21pt, weight: "bold")[How many resets does an undo map need?]
  #v(3pt)
  #text(size: 14pt)[Temporal dependence and reward-free sensor calibration]
  #v(10pt)
  #text(size: 11.5pt)[#link("https://github.com/B4hjji")[B4hjji] #h(4pt) #emph[(project maintainer)]]
  #v(1pt)
  #text(size: 10pt)[20 December 2026]
]
#v(9pt)
#block(inset: (x: 20pt))[
  #set text(size: 10pt)
  #align(center)[*Abstract*]
  A longer trajectory need not improve the estimate of an undo map, even when the expected feature design has full rank. We construct a two-state transfer problem in which each reset provides only one independent observation. With eight resets and bias $1/4$, the minimax probability of choosing the wrong orientation is 24.30% for every even horizon. Under unpaired, reward-free sampling, the resulting policy loss conflicts with the horizon dependence in Theorem 3.6 of Mahajan, Pacchiano and Zhang [1]. A second construction shows that two least-squares estimators can fail even with independent frames. We derive the exact likelihood for a model with random state refreshes and a sufficient transfer bound for a projected estimator. In 81,920 matched Pendulum trials, a learned stopping rule used 1.70 resets on average and exceeded 0.1 radians of calibration error in 3.25% of trials. In a separate paired experiment, a model using known dynamics achieved lower average cost and error. On Acrobot, more accurate calibration did not consistently improve control.
  #v(3pt)
  *Keywords* #h(4pt) Transfer reinforcement learning, undo maps, temporal dependence, sensor calibration
]

= Introduction
Gupta et al. [2] study transfer by undoing a change in representation. LUMOS [1] aligns statistics of source and target observations under shared open-loop actions. The target need not disclose rewards. Its theoretical analysis uses a design matrix built from expected features at different times.

Two sources of variation enter this design. An action sequence can make the expected feature vectors point in different directions. The random error in every one of those vectors can still come from a single draw. We isolate the distinction and then ask whether a controller can use the quality of its measurements to decide when to reset.

*Scope of the two-world test.* One learner knows the source and both candidate worlds. Only the fixed orientation is unknown. It sees features and actions from independent, unpaired rollouts [9]. It has no latent labels, shared seeds, chosen starts or target rewards. The original paper evaluates a frozen feature policy [1, §§2, 3.3]. Our first lower bound also allows reward-free history within a single deployment episode (§2.1). Training randomness enters the failure probability. Policy randomisation enters the expected value.

= A two-state counterexample

Let the horizon $H$ be even. At each reset draw $z in {-1,+1}$ with $Pr(z=1)=(1+b)/2$, $0<b<1$. The state remains fixed. Each action $a in {-1,+1}$ earns $(a z - 1)/2$. Choosing $a=z$ earns zero at every step, so future optimal value is zero. In world $s in {-1,+1}$ the target observes $y=s z$, while the source observes $z$.

The state map sends $y$ to $s y$. For §3.3 of [1] augment either observation with the action. The learner can compute both action features. Set
$ phi_S = (1,a z)^top / sqrt(2), quad phi_T = (1,a y)^top / sqrt(2), quad
theta_S = (-1,1)^top /sqrt(2), quad U_s = "diag"(1,s). $
Thus $U_s phi_T=phi_S$ and $Q^* = theta_S^top phi_S$. Feature and parameter norms equal one. Every row of the map has unit norm. The source oracle returns $(1,a_t b)^top /sqrt(2)$. For a balanced fixed action sequence the target expected feature is $m_t=(1,a_t s b)^top /sqrt(2)$ and
$ Sigma = H^(-1) sum_(t=1)^H m_t m_t^top = "diag"(1,b^2)/2. $
This is the uncentred design in Theorem 3.6. Its smallest eigenvalue stays positive for fixed $b$. Although the learner can vary the actions, all target observations within a trajectory reveal only one sign.

*Proposition 1* (Policy loss under persistent observations). Let $p_n$ be the probability that a binomial variable with parameters $n,(1+b)/2$ is below $n/2$, plus half its tie probability. For at least one orientation the probability, over training, of worst-state value loss at least $H/2$ is at least $p_n$.

_Proof._ All subsequent observations and decisions can be simulated from the $n$ reset signs and private randomness. The count of positives is sufficient. The likelihood ratio increases with this count and crosses one at a tie. The equal-prior Bayes test is majority vote with fair ties, and reflection makes its two errors equal. Thus its Bayes error $p_n$ is also minimax. Now use the fitted policy to predict the orientation. On the constant reading $+1$, predict positive if its expected number of positive actions exceeds half the horizon. A wrong prediction costs at least $H/2$ in expectation at the reachable state $z=s$. The decoder can compute this count without knowing $s$. The harder world may depend on the learner and horizon. #h(1fr) $square$

*Implication for Theorem 3.6.* Write $lambda=lambda_min$. For $n >= frac(6,H lambda) ln(frac(3 d_T d_S,delta))$, Theorem 3.6 of [1] gives the following rate with probability at least $1-delta$.
$ norm(V_T^* - V_T^(hat(pi)))_infinity <= tilde(O) lr((sqrt(frac(H,n lambda)) sqrt(d_T + 2 ln(frac(3 d_S,delta))))). $
Take $n=8$, $b=1/4$ and confidence error $delta=0.1$. Then $p_8=127413/524288$, and $lambda_min=1/32$. The sample threshold in [1] holds for even $H>=116$. The proposed upper rate grows as $sqrt(H)$ up to logarithms at these fixed parameters, whereas the loss event above grows linearly and has probability greater than 0.1. This contradicts a uniform rate hiding only constants and logarithms. Unknown constants preclude locating the first violating horizon.

== Exact minimax tail probabilities

Let $L_s$ be either worst-state loss or expected loss under the actual reset law. For a positive tolerance $t$, define
$ R(t)=inf_A max_(s in {-1,1}) Pr_s (L_s (A) >= t). $
Here $A$ ranges over randomised learners that return frozen policies. For worst-state loss put $c=H/2$. For reset loss put $c=(1-b)H/2$. Then
$ R(t)=cases(p_n & "if " 0<t<=c, 0 & "if " t>c). $

*Lower bounds.* Proposition 1 proves the first case for worst-state loss. For reset loss, fix the training output. At each reading the worlds require opposite actions. Their mistake probabilities at that reading sum to one. Each reading has mass at least $(1-b)/2$. Summing over the two readings and all times gives $L_+ + L_- >= (1-b) H$. A decoder picks the smaller of the two hypothetical losses, breaking ties arbitrarily. On error the true loss is at least their average. The testing bound applies again.

*Attainment.* Majority with a fair training coin on ties yields loss zero or $H$ and error $p_n$ in either world. Above the threshold a uniform distribution over actions has worst-state loss $H/2$. Always choosing the positive action has reset loss $(1-b) H/2$ in either world. These two policies explain why replacing $>=$ by $>$ changes the result at $t=c$.

*History and adaptive actions.* Section 3.3 of [1] fixes one open-loop probe. Even if training actions depend on past readings, neither action changes $z$. During a single test episode, given the reading, a frozen controller can simulate its entire reward-free history using its own random coins. The same decoders apply to the resulting expected action counts. Extra independent resets must be counted.

*Random probes.* If $m$ is the mean action, the off-diagonal of $Sigma$ is $s b m/2$. On $abs(m)<=1/2$, determinant divided by trace gives $lambda>=3 b^2/(8(1+b^2))$. Independent fair actions satisfy this event with probability at least $1-2 exp(-H/8)$. Conditional on any independent probe the testing bound still holds. Thus some world has joint probability at least $(1-2 exp(-H/8)) p_n$ of a well-conditioned probe and loss at least $H/2$. The target matrix is unknown. Its off-diagonal could reveal $s$.

*Growing sample size.* Keep $b=1/4$ and double the horizon for each additional reset. Set $H=2^n$ and $delta=frac(1,2)(3/8)^n$. Then
$ ln(1/delta)=n ln(8/3)+ln 2=frac(ln(8/3),ln 2) ln H + ln 2. $
All reset signs point the wrong way with probability $2 delta$, so $p_n>=2 delta$. The sample threshold is $O(n/H)$. The upper rate is $O(sqrt(H))$ up to fixed powers of $ln H$, hence $o(H)$. Section 2 uses fixed confidence.

*Reward feedback.* Let the deployed agent use a single reward $R$ from action $a$. Then $z=a(2R+1)$, so total loss is at most one. A paired state or a labelled target feature table also reveals the orientation.

== Least-squares estimation

*Persistent observations.* Write $mu_y = (sum_i y_i)/n$ for the average of the $n$ target reset readings. First regress exact source means on all $n H$ individual target rows without an extra intercept. A balanced probe makes the empirical predictor moment $I/2$ and the response–predictor moment $"diag"(1,b mu_y)/2$. The map is $"diag"(1,b mu_y)$, even at a tie. Its second-row error in the design norm is
$ b/sqrt(2) abs(s-b mu_y) >= b(1-b)/sqrt(2). $
Lemma B.2 of [1, p. 12] bounds the design norm of a fixed row. Its proof invokes least squares [1, p. 13]. Under the pooled interpretation this positive floor contradicts the claimed decay at fixed even $H$ as $n$ grows. Shrinkage alone preserves the majority sign.

Instead average the target features across episodes at each time before fitting. The map is now $"diag"(1,b/mu_y)$ off ties. At a tie only this mean design is singular. When $s mu_y<0$, both unconstrained fits lose $H$. At $n=8$, $b=1/4$ this event has probability $2305341/16777216$ (13.74%) in *each* world, without counting ties.

*Independent observations.* Draw $z$ independently each frame with $Pr(z=1)=3/4$. Set $y=-z$, $c_+ = -1/4$, $c_- = -1/2$ and reward $R=-(bold(1){a != z})/2$, where braces indicate an indicator. Use
$ phi_S=(R,c_a)^top, quad phi_T=((bold(1){a=y})/2,c_a)^top, quad U_*="diag"(-1,1), quad theta_S=(1,0)^top. $
The first target coordinate is computable from the reading. Again the map is exact, all required norms are at most one and optimal continuation earns zero. Alternating actions give target means $(1/8,-1/4)^top$ and $(3/8,-1/2)^top$. Their design and the average conditional covariance are
$ Sigma=1/64 mat(5,-7;-7,10), quad C=1/64 mat(3,0;0,0), quad det Sigma=1/4096. $
For predictors averaged over $k$ draws, the population fit is $U_* Sigma (Sigma+C/k)^(-1)$. Writing $w$ for its first row and $Delta(z)$ for the fitted score of $+1$ minus that of $-1$ gives
$ w=lr((frac(-k,k+30),frac(21,k+30))), quad Delta(z)=frac(21+2 k z,4(k+30)). $
Both gaps are positive for $k<=10$. At $k=8$ even the smaller gap is $5/152$.

Fix $n=8$. Individual rows use $k=1$ and timewise averages use $k=8$. As even $H$ grows, empirical moments converge almost surely by the strong law for each action separately. Inversion is continuous at the nonsingular limit. With probability tending to one both fits always choose $+1$ and lose $H/8$ under the reset law. This second example concerns these two regressions. A learner told that the first target coordinate equals $-R$ succeeds immediately by minimising it. Neither calculation simulates the neural objective in Algorithm 1 of [1].

= Average loss and hidden state refreshes

== Expected loss under the reset distribution
Return to the persistent sign in §2. A separate exact calculation enumerates the 256 training strings and four deterministic single-step decision tables. Linearity extends the calculation to randomised policies. Under equal priors, the best average loss per step is $p_(n+1)$ because the current reading gives one further sample for predicting $s$ before choosing $a=s y$. Repeating that reading adds nothing. At eight training resets with $b=1/4$, the optimal average loss per step is
$ p_9 = frac(14369989,67108864) = 0.2166180163 dots.c approx 21.66%. $
The pre-deployment orientation error is $p_8$ instead.

== Likelihood under random refreshes
At each transition, keep the latent state with probability $1-r$ or draw from the original distribution with probability $r$. The refresh flag is hidden. Assume known $r,b$ and restrict likelihoods to paths of positive probability. Every one-time marginal, optimal action value and expected design above remains unchanged. The transition probability from $i$ to $j$ under orientation $s$ is
$ P_s (j ∣ i)=(1-r) bold(1){i=j}+frac(r,2)(1+s b j). $
Define $A="atanh"(b)$ and $C="atanh"(frac(r b,2-r))$. Here $0<=r b/(2-r)<=b<1$. The log likelihood ratio in favour of positive orientation is
$ ell = 2 C sum_(t=1)^H y_t + (A-C)(y_1+y_H). $
The initial contribution is $2 A y_1$. Dividing the two transition probabilities gives log ratio $2 C j$ on a stay and $2 A j$ on a switch. Both equal $C(i+j)+A(j-i)$. The differences telescope, leaving the endpoint term above. Sum over paths and take the sign. At $r=1$ use all frames. At $r=0$ use one sign per episode.

#plot(1, "results/dependence.png", [Eight episodes, 16 frames each, bias 0.25. A uses independent constant blocks of known length. B integrates over hidden random refreshes. Every point has the same expected feature Gram matrix. The right panel shows exact probabilities from a dynamic program.])

#set par(leading: 0.49em, spacing: 0.80em)
= Information per trajectory

== Hellinger affinity and reset cost
Write $u=sqrt(1-b^2)$ and $v=sqrt((1-r/2)^2-(r b/2)^2)+r u/2$. The affinity between the two path laws, defined by summing the square roots of corresponding probability products, is
$ F_H = u v^(H-1). $
Indeed the initial affinity is $u$. Each row of the entrywise geometric mean of the transition matrices sums to $v$, so summing out the last state multiplies the remaining expression by $v$. This specialises the Markov path identity of Kazakos as presented by Daskalakis et al. [5, Lemma 5].

For $n$ independent trajectories the affinity is $F_H^n$. The optimal equal-prior error $p$ satisfies
$ (1-sqrt(1-F_H^(2n)))/2 <= p <= F_H^n/2. $
The upper bound follows from the pointwise minimum being at most the geometric mean. The lower bound follows by factoring the absolute probability difference into the sum and difference of square roots and applying Cauchy–Schwarz. For small $b$ at fixed $H$, the leading term of $-log F_H$ is $b^2(1+(H-1)r/(2-r))/2$ using natural logarithms. At this order an extra frame contributes a fraction $r/(2-r)$ of the information in a fresh draw.

*Reset cost.* If the first observation costs $d$ transition units including reset, negative log affinity per cost is $(-log u -(H-1)log v)/(d+H-1)$. It increases with horizon when $d(-log v)>-log u$. Otherwise shorter episodes are at least as good by this measure. At $b=1/4$ and $r=1/4$ the crossover is about 7.11. This criterion can rank experiments differently from exact testing error. At $d=7$ and cost 16, two length-two paths have affinity 0.92903 and error 36.04%. One length-ten path has higher affinity 0.92950 but lower error 34.28%, by exact enumeration.

== Numerical verification
Figure 1 compares fixed blocks with hidden refreshes at the same budget. Table 1 gives the hidden-refresh results.
#tab(1, [Orientation error with hidden state refreshes.],
  [The dynamic program tracks positive visits, the initial sign and the current sign, then convolves visits and endpoint counts over eight trajectories. Simulations use 100,000 bundles per setting, counting a tie as half an error. The projected sign fit reduces to majority in this example. Singular fits receive a fair tie decision.],
  (1.2fr,1fr,1fr,1fr), [Refresh rate], [Optimal], [Majority], [Simulated optimal],
[0], [24.30%], [24.30%], [24.29%],
[1/16], [18.97%], [19.86%], [18.92%],
[1/4], [10.16%], [11.10%], [10.05%],
[1/2], [3.98%], [4.23%], [4.04%],
[1], [0.21%], [0.21%], [0.19%])

= A sufficient condition for policy transfer

Mahajan et al. [1] invoke random-design regression in Appendix B. Hsu, Kakade and Zhang [3, §2.3] use independent sample pairs. In the transfer problem the expected source feature is a response and the observed target feature is random. Dependence of the resulting residuals matters even if episodes start independently. Work on regression from multiple trajectories [4] gives context for why the data-generating assumptions are material.

#block(breakable: false)[*Projected estimator.* Let $X$ be the random matrix of target feature columns from a trajectory, $M=E X$ and $S=U_* M$ the known source means. Assume $lambda=lambda_min (M M^top/H)>0$. Fix $B in RR^(H times q)$ independently of fitting data. Its orthonormal columns must span a space containing the rows of $M$, so $d_T <= q <= H$. A basis of the row space of $S$ works when $U_*$ is injective, which requires $d_S >= d_T$. The identity always works.]

Define $G=E[(X-M)^top (X-M)]$ and $tau_B="tr"(B^top G B)$. Given the sample mean $hat(M)$ from independent copies of the same trajectory law, form $D=hat(M) B$ and $hat(U)=(S B) D^dagger$ with the Moore–Penrose inverse.

*Proposition 2* (Projected estimation error). Set $eta=sqrt(tau_B/(n H delta))$. If $eta<sqrt(lambda)$, then with probability at least $1-delta$,
$ norm(hat(U)-U_*)_"op" <= norm(U_*)_"op" eta/(sqrt(lambda)-eta). $
The greedy policy's worst-state loss is at most the right side multiplied by $2 H norm(theta_S)_2$, provided $norm(phi_(T,t)(x,a))_2<=1$ and $Q^*_(T,t)(x,a)=theta_S^top U_* phi_(T,t)(x,a)$ at every state, action and time. Matching means alone cannot imply this identity.

_Proof._ Cross terms vanish across centred independent episodes, so $E norm((hat(M)-M)B)_F^2=tau_B/n$. Markov's inequality bounds the operator error by $sqrt(H) eta$ on the stated event. Zero variance gives zero error directly. Projection preserves the rows of $M$. The least singular value of $D$ is therefore at least $sqrt(H)(sqrt(lambda)-eta)$. Subtract $U_* D D^dagger=U_*$ and use the reciprocal singular value to bound the inverse. At each step the greedy action loses at most twice the uniform action-value error. Sum over the horizon. #h(1fr) $square$

For independent frames with unit-bounded feature norms $tau_B<=q$. If the entries of $G$ obey $abs(G_(i,j))<=rho^abs(i-j)$ for $0<=rho<1$, the maximum absolute row sum gives $tau_B<=q min(H,(1+rho)/(1-rho))$. The hidden-refresh chain satisfies this with $rho=1-r$ for positive $r$. Arbitrary dependence allows a factor $H$. The bound is sufficient and can be vacuous. The confidence factor is $1/sqrt(delta)$. Appendix A gives a logarithmic alternative for independent blocks.

*Conditioning in the sign model.* For the sign chain $G_(i,j)=frac(1-b^2,2) a_i a_j (1-r)^abs(i-j)$. A refresh erases the previous correlation. With the constant and balanced action basis, $tau_B$ is $(1-b^2)H/2$ for persistence and $1-b^2$ for independent frames. At $b=1/4$, $delta=0.1$, the condition requires $n>150$ or $n H>300$, respectively. It gives no assurance at eight persistent resets. These are population conditions.

= Adaptive calibration on Pendulum

We tested whether the amount of useful information varies across resets in a continuous control task. Each Pendulum-v1 calibration episode [6] contains 16 readings from 15 fixed open-loop torques. Source and target reset independently. The target hides velocity and reports $exp(i(theta_t+alpha+epsilon_t))$ with a fixed unknown offset $alpha$ and independent Gaussian noise of standard deviation 0.03 rad. No target rewards or privileged states enter calibration.

A source-trained network maps readings relative to the first frame to a complex estimate of the conjugate first source reading. Multiplication by the first target reading gives a vote for the offset. A second network predicts a positive weight $w$ using the same relative inputs. It minimises $w(2-2 cos e)-ln w$ on simulated vote errors $e$. The controller stops at a tuned cumulative weight threshold or eight episodes. Its estimate is the argument of the weighted sum of unit votes.

Under a constant rotation every relative input stays fixed. The votes rotate together, so the cost and absolute error have the same joint law for every fixed offset under the matched noise model. Following the principle of separate risk validation [7], training and threshold selection precede independent testing. The main event is absolute circular error over 0.1 rad. A preliminary simultaneous confidence procedure cost 6.71 episodes on average and was set aside before the replication.

== Comparison with fixed and randomised budgets
For each of five fitted models, 16,384 fresh bundles contain eight potential episodes. Unused suffixes allow paired comparisons and never affect stopping. For each fixed budget $j$ from one to eight, invert the one-sided Bernoulli Chernoff inequality for a lower risk bound $L_j$. Also bound adaptive risk above, and adaptive mean cost above by $C$ using Hoeffding's inequality for costs in $[1,8]$. Allocate 0.001 per statement for at least 95% joint confidence over 50 statements.

Minimise $sum_j q_j L_j$ over probability vectors with $sum_j j q_j <= C$. A vertex uses at most two budgets. The resulting floor (Table 2) covers any data-independent choice of budget with equal or lower mean cost, for the same fitted estimator and schedule.
#tab(2, [Calibration risk and episode cost across five probe schedules.],
  [Results are conditional on the five fitted models. Different estimators and new sensors fall outside this comparison. Mean control return was −441.36 for adaptive stopping and −438.10 for three fixed episodes. Higher is better.],
  (1fr,1.2fr,1.1fr,1.3fr,1.45fr),[Probe],[Mean resets],[Failures],[Risk upper],[Mixture lower],
[0],[1.837],[3.10%],[3.63%],[6.37%],
[1],[1.537],[3.53%],[4.09%],[10.20%],
[2],[2.024],[3.12%],[3.65%],[7.98%],
[3],[1.558],[3.35%],[3.90%],[9.38%],
[4],[1.542],[3.14%],[3.67%],[8.94%])

== Comparison with a physics-based estimator

An internal AI reviewer tried a physical model on the original data and suggested choosing one calibration episode with probability 0.35 and two otherwise. We fixed this mixture before drawing a fresh set of 4,096 bundles per schedule. We reused the five models and thresholds from §6. Each comparison shares the same noisy paths. This exploratory comparison covers the tested 0.73 rad offset at noise level 0.03 rad. The physical fit uses a discrete starting grid, so other offsets may give different results.

The alternative runs the offset-only solver in §8 with one or two paths, each with its own initial angle and velocity. It knows the simulator equations at deployment. The neural estimator uses learned weights. Their computational costs differ. The comparison counts only resets. We integrate out the advance coin, so each bundle contributes 0.35 times its one-path failure indicator plus 0.65 times its two-path indicator.

#tab(3, [Comparison with a physics-based mixture on 4,096 trials per schedule.],
  [Each failure is an absolute wrapped offset error above 0.1 rad. The mixture column integrates out the budget coin. Neural risk is 696/20,480 or 3.40%. Pooled cost uses 34,747 resets across 20,480 trials before rounding.],
  (.62fr,1.03fr,1.18fr,1.13fr,1.17fr,1.12fr),[Probe],[Neural cost],[Neural errors],[1-path errors],[2-path errors],[Mixture risk],
[0],[1.848],[135],[288],[13],[2.67%],
[1],[1.547],[147],[273],[16],[2.59%],
[2],[2.001],[136],[344],[18],[3.23%],
[3],[1.563],[158],[298],[17],[2.82%],
[4],[1.523],[120],[308],[18],[2.92%],
[Pooled],[1.697],[696],[1,511],[82],[2.84%])

*Pooled comparison.* In Table 3 the physical mixture reduced risk by 0.56 percentage points (pointwise 95% interval 0.27 to 0.84) and mean cost by 0.047 resets (0.035 to 0.059). Intervals use the paired differences within each fixed schedule. For five independent groups of size $N$, the standard error of the equally weighted mean is $sqrt(sum_j s_j^2 / N)/5$, where $s_j^2$ is the within-group sample variance. We use a normal multiplier of 1.96.

The physical mixture costs 1.65 in expectation, more than the neural rule on probes 1, 3 and 4. Its pooled advantage rules out a general efficiency claim for the learned approach. Table 2 remains a comparison within one estimator family.

*Control return.* On the original return subset, adaptive minus fixed two averaged +5.06 points (3.50 to 6.73), while adaptive minus fixed three averaged −3.26 (−4.60 to −1.93). These pointwise 95% intervals resample 1,024 paired bundles within each schedule 5,000 times. The budgets differ. The fresh physical comparison measured calibration alone.

= Hidden velocity and sensor mismatch

== A causal velocity estimate
A separate experiment used five unseen torque schedules, 1,024 independent calibration bundles per schedule and condition, and fresh models. The original controller inferred angular velocity by subtracting consecutive noisy angles and dividing by 0.05 seconds. The alternative predicts the next angle and speed from the previous action using source physics. It corrects angle by 0.55 times the wrapped prediction error and speed by 0.12 times that error divided by the time step.

Both controllers used the same calibrated offset and a common grid policy trained by value iteration. For the first 256 bundles per schedule, each controller ran six fresh 200-step episodes using paired starts and common sensor shocks. Each interval in Table 4 resamples whole bundles 5,000 times within the five fixed schedules.
#tab(4, [Paired differences in Pendulum return under three sensor conditions.],
  [The warp adds $0.25 sin(2 theta)$ to the measured angle. The observer uses known physics to filter both angle and speed. The gain cannot be attributed to velocity alone. Intervals are pointwise and descriptive.],
  (1.45fr,1fr,1fr,1.85fr),[Sensor],[Differencing],[Observer],[Gain and 95% interval],
[Matched noise],[−440.2],[−149.3],[290.9   (287.9, 293.8)],
[Noise 0.10],[−889.5],[−427.5],[462.0   (452.3, 472.0)],
[Warp +0.25],[−505.3],[−283.9],[221.5   (214.3, 228.8)])

== Selective deployment under sensor mismatch
A classifier trained only on source simulations received increments, second differences and absolute second differences from the first four paths. Training used matched, clean and correlated readings as acceptable examples and high noise and warps of amplitude ±0.25 as negative examples. Its threshold was the 90th percentile of the score on separate matched bundles. Rejections cost four episodes. For accepted cases we charged at least four, including any additional episodes required by the stopping rule.

The test required deployment on at least 80% of trials and no more than 5% failures among accepted cases. Only the matched, clean and correlated conditions passed out of twelve. Under matched noise, 4,590 of 5,120 trials were accepted. There were 174 failures among them (3.79%), and mean cost rose from 1.88 to 4.03 resets. The fixed four-episode estimator without rejection had 62/5,120 failures (1.21%) at essentially the same cost.

*Failure under negative distortion.* At warp −0.10, the detector accepted 3,728 of 5,120 bundles. Of those accepted, 1,687 failed (45.25%). At noise 0.10, it rejected every trial. No conditional error rate can be estimated when nothing is accepted.

#pagebreak()
= Joint estimation of distortion and initial conditions

After inspecting the detection failures, we froze a separate exploratory study with five new probes, 256 bundles per probe per condition and four episodes per bundle. We compared the weighted network with two fits using known simulator physics. One estimates only an offset and the initial conditions. The other also estimates a shared coefficient $c$ in
$ y_t = theta_t + alpha + c sin(2 theta_t) + epsilon_t quad ("mod " 2 pi). $
The joint fit estimates ten quantities from 64 angle readings. Twelve coarse offset candidates initialise the search. For the two best candidates the damped least-squares search scores 17 parameter settings each using analytic sensitivities. Initial speeds remain in $[-1,1]$ and $abs(c)<=0.35$. This restriction keeps the fitted observation function strictly increasing before wrapping. Six Newton iterations invert the sensor for feedback. Every method uses the same causal observer for control.

#plot(2, "results/inverse.png", [Each row represents 1,280 bundles. Noise labels specify standard deviation in radians. Warp rows include 0.03 noise. The last row adds $0.15 sin(3 theta)$, outside the fitted family. The dotted line marks 5% offset failures. All fits are scored.])

*Model misspecification.* In Figure 2 the joint fit stayed below 5% observed failures in seven conditions. Each modelled warp gave 0/1,280 failures. The four conditions reused the same underlying draws. At warp −0.20, its mean return was −145.0, compared with −770.3 for the offset-only fit. The paired improvement was 625.3 points (95% interval 622.1 to 628.3).

Without warp, fitting an extra coefficient sometimes hurt. At noise 0.10, the offset-only fit failed on 25 trials and the joint fit on 37. On the third harmonic the joint fit failed on 200 of 1,280 trials (15.625%), compared with 92 for the simpler fit. Joint-only versus offset-only failures numbered 19 versus 7 under strong noise and 152 versus 44 under the third harmonic. The numerical search can also miss a correct solution. In a noiseless single-path test the two retained starts missed by 2.63 rad. Trying all twelve recovered the offset. All reported comparisons retain the original two starts.

= Two-link control and sequential transfer

== Independent rotations on Acrobot
Acrobot-v1 [6] has two joint angles and two velocities. We hid both velocities and applied independent constant rotations to the angular channels. The estimator uses each channel relative to its own first frame. A joint network trained on 8,192 source paths predicts two complex corrections. Under the resulting two-angle rotation, the votes transform separately. A second-harmonic distortion of amplitude 0.20 in each channel tests a change beyond pure rotation.

The primary score is the larger of the two absolute circular errors. The experiment used one probe, 1,024 calibration bundles per condition and budgets of one, two, four and eight resets. For each budget, 256 starts tested a fixed swing-up policy based on angles and finite-difference velocities. The full-state reference in Table 5 used the same action rule with true angles and velocities.
#tab(5, [Acrobot calibration error and mean return at four resets.],
  [Four calibration paths with independent 0.03 rad noise. Returns are undiscounted over at most 500 steps. The narrow reset distribution makes initial-angle averaging a strong baseline. The unchanged controller earned a higher mean return than every calibrated controller with hidden speed. This weakens any claim of general control improvement.],
  (1.65fr,1.05fr,1fr,1fr),[Method],[Angle error],[Failures],[Return],
[First-frame mean],[0.03578],[1/1,024],[−109.52],
[Timewise means],[0.00603],[0/1,024],[−110.62],
[Joint network],[0.00462],[0/1,024],[−110.57],
[No correction],[2.09182],[1,024/1,024],[−98.43],
[Oracle offset],[0],[0/1,024],[−111.25],
[True state],[—],[—],[−96.93])

*Additional check.* Removing both absolute angle terms and using positive torque when the second estimated velocity exceeds or equals 0.4 times the first gave −93.88. Wrapped differences cancel constant rotations. On all 256 noisy starts this rule earned identical returns with and without offset correction. This post hoc comparison shows that the reference policy is no performance ceiling.

== Six successive target tasks
A separate Pendulum experiment tracked six successive offsets in 256 simulated streams. One setting added independent 0.04 rad Gaussian increments to a shared offset. The other drew each new offset uniformly. We pooled votes from a cubic temporal feature estimator and compared with fresh estimates. At four episodes per task, pooling reduced average error on tasks two through six from 0.109 to 0.071 rad under drift. Under jumps it raised error from 0.105 to 0.954 rad. Halving previous evidence each task still gave 0.379 rad under jumps.

The two-state example separates action coverage from information about the map. In the continuous tasks, deciding when to reset, choosing a sensor model and estimating velocity each changed performance. The gain from a better offset depended on the policy using it. A general transfer study should therefore report both calibration and downstream return.

= Discussion and limitations

The exact result concerns successive observations per episode under the feature-only interpretation of [1]. A fresh simulator for each time coordinate, privileged target labels or paired states would change the inference problem. The projected bound concerns a different estimator. The experiments use independently implemented controls and restricted comparisons. They do not reproduce the published LUMOS benchmarks or invalidate their measured returns.

The search found prior work on trajectory matching, dependent samples, Markov testing and risk calibration. An earlier ICLR review questioned identifiability [8]. A NeurIPS reviewer flagged high variance under stochastic dynamics [9]. The authors acknowledged the concern and clarified how rollouts start. The public exchanges inspected contained no matching full-rank counterexample. Neither search coverage nor numerical checks establish priority. Three AI agents challenged the draft. Publication priority remains unestablished.

#pagebreak()
#heading(numbering:none)[Reproducibility and disclosure]
Run the repository script #raw("./reproduce.sh") under Python 3.12. The archive includes simulation code, frozen plans, trial data, summary tables and tests. Appendix A gives the exact arithmetic and file locations. A dual optimisation calculation checks the advance-budget comparison. A clean checkout reproduced the results on the same machine. All empirical results come from simulations. The protocols were fixed locally in stages, without public preregistration.

#small[AI was used as a tool to assist with writing and creating some of the code for the experiments (NeoHorse 1 9B GGUF and Qwen 3.5 4B GGUF), while oversight and most of the work remained with humans. Three AI agents challenged the draft. No BU affiliation, author endorsement or claim of priority is implied. All reported experimental outcomes are simulated.]

The maintainer credit identifies the repository account.

#heading(numbering: none)[References]
#set text(size: 10.4pt)
#reference(1)[M. Mahajan, A. Pacchiano and X. Zhang (2026). #link("https://arxiv.org/abs/2611.23081")[Learning to Undo: Transfer Reinforcement Learning under State Space Transformations]. arXiv:2611.23081v1. §§2–3, Theorem 3.6 and Appendices B, E.]

#reference(2)[A. Gupta, T. Moskovitz, D. Alvarez-Melis and A. Pacchiano (2022). #link("https://arxiv.org/abs/2211.14469")[Transfer RL via the Undo Maps Formalism]. arXiv:2211.14469.]

#reference(3)[D. Hsu, S. Kakade and T. Zhang (2014). #link("https://www.cs.columbia.edu/~djhsu/papers/ridge-focm.pdf")[Random Design Analysis of Ridge Regression]. Foundations of Computational Mathematics 14, 569–600. §2.3.]

#reference(4)[S. Tu, R. Frostig and M. Soltanolkotabi (2024). #link("https://jmlr.org/papers/v25/23-1145.html")[Learning from many trajectories]. JMLR 25(216), 1–109.]

#reference(5)[C. Daskalakis, N. Dikkala and N. Gravin (2018). #link("https://proceedings.mlr.press/v75/daskalakis18a.html")[Testing Symmetric Markov Chains From a Single Trajectory]. COLT. Lemma 5, attributed there to D. Kazakos (1978).]

#reference(6)[Farama Foundation. Gymnasium 1.4.0. #link("https://gymnasium.farama.org/environments/classic_control/pendulum/")[Pendulum-v1] and #link("https://gymnasium.farama.org/environments/classic_control/acrobot/")[Acrobot-v1]. Dynamics and reward definitions.]

#reference(7)[A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan and L. Lei (2021). #link("https://arxiv.org/abs/2110.01052")[Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control]. arXiv:2110.01052.]

#reference(8)[#link("https://openreview.net/forum?id=3kTb7Iortf")[Earlier ICLR submission 21846], review rs70kaHTej, weaknesses field. Consulted via #link("https://huggingface.co/datasets/davidheineman/iclr-2026")[D. Heineman's ICLR 2026 archive], main split, row 18436.]

#reference(9)[Mahajan, Pacchiano and Zhang. #link("https://openreview.net/forum?id=pKncWGhXfk&noteId=V4en58WIrp")[NeurIPS 2026 response to reviewer xqKP], submission 25490, items 2 and 8–10 and follow-up discussion.]

#reference(10)[C. McDiarmid (1989). #link("https://doi.org/10.1017/CBO9781107359949.008")[On the method of bounded differences]. In J. Siemons (ed.), _Surveys in Combinatorics, 1989_. Cambridge University Press, Lemma 1.3.]

#set text(size: 10.9pt)
#pagebreak()
#counter(heading).update(0)
#set heading(numbering: "A.1")
= Independent blocks and exact probability checks

== Concentration for independent blocks
Retain §5 and fix the basis independently of the observations. Assume independent, identically distributed episodes. Within each episode the frame indices are partitioned into fixed independent blocks $g$ of at most $L$ frames. Dependence within a block is arbitrary. Target feature norms are at most one. Proposition 2 holds with
$ eta_"block"=sqrt(frac(q L,n H)) lr((1+sqrt(2 ln(q/delta)))) $
in place of $eta$, provided $eta_"block"<sqrt(lambda)$. Hidden refresh times need not give such a fixed partition.

_Proof._ Fix one unit column $v$ of $B$. Write $Z=(hat(M)-M)v$ and $c_g=sum_(t in g) abs(v_t)$. Cauchy–Schwarz gives $sum_g c_g^2 <= L$. The uncentred weighted contribution from a block has norm at most $c_g$. Centring can only decrease its expected squared norm. By independence of all episode-block pairs, cross terms vanish and
$ E norm(Z)_2^2 <= frac(1,n) sum_g c_g^2 <= L/n, quad E norm(Z)_2 <= sqrt(L/n). $
Changing one block in one episode changes $norm(Z)_2$ by at most $2c_g/n$. Summed over all blocks and episodes the squared change bounds total at most $4L/n$. McDiarmid’s bounded differences inequality [10] therefore gives
$ Pr(norm(Z)_2 - E norm(Z)_2 >= t) <= exp(-frac(n t^2,2L)). $
Use $t=sqrt(frac(2 L,n) ln(q/delta))$ and a union bound over the $q$ columns. The Frobenius error is at most $sqrt(H) eta_"block"$ with probability at least $1-delta$. The singular value and greedy-policy steps in §5 now apply unchanged. #h(1fr) $square$

== Exact risk calculation
Let $J$ count positive readings when $s=1$. For $m$ draws at bias $1/4$, each count $j$ has probability $binom(m,j) frac(5^j 3^(m-j),8^m)$. Sum the masses for $2j<m$ and half the mass at equality. The calculations require no simulation.
#block(inset:(x: 14pt,y: 5pt),stroke:(top: 0.45pt,bottom: 0.45pt),width:100%,breakable:false,[
#set text(size:10pt)
```python
from fractions import Fraction
from math import comb
for m in (8, 9):
    print(sum(Fraction(comb(m,j) * 5**j * 3**(m-j), 8**m)
              * (1 if 2*j < m else Fraction(1, 2))
              for j in range(m//2 + 1)))
```
])
#small[In the #link("https://github.com/B4hjji/undo-map-evidence")[project repository], #link("https://github.com/B4hjji/undo-map-evidence/blob/main/experiments/audit.py")[audit.py] independently enumerates the histories. See the #link("https://github.com/B4hjji/undo-map-evidence/blob/main/docs/theory.md")[theory supplement] and the #link("https://github.com/B4hjji/undo-map-evidence/blob/main/reproduce.sh")[replay script].]
