#set document(title:"Why 128 readings can tell you as little as one")
#let navy=rgb("#162f46")
#let teal=rgb("#006761")
#let rust=rgb("#99432a")
#let light=rgb("#e9f4ef")
#let muted=rgb("#455d72")
#let sans="Libertinus Sans"
#let label(body)=text(font:sans,weight:"bold",size:10pt,fill:teal,body)
#let aside(body)=text(size:10pt,fill:muted,body)
#set page(paper:"a4",margin:(x:22mm,top:23mm,bottom:22mm),
 header:context [#label[READING GUIDE]#h(1fr)#aside[Reinforcement learning   /   Worked examples]#v(4pt)#line(length:100%,stroke:0.6pt+teal)],
 footer:context [#line(length:100%,stroke:0.4pt+muted)#v(4pt)#aside[Companion to  #emph[How many resets does an undo map need?]]#h(1fr)#label[#counter(page).display("01")   /   08]])
#set text(font:"Libertinus Serif",size:12.5pt,fill:navy,lang:"en")
#set par(leading:0.61em,spacing:1.02em)
#show heading.where(level:1): it => block(above:0pt,below:15pt,text(font:sans,size:24pt,weight:"bold",it.body))
#show heading.where(level:2): it => block(above:16pt,below:6pt,text(font:sans,size:15pt,fill:teal,weight:"bold",it.body))
#show link: it => underline(text(fill:teal,it))
#let boxnote(tag,body)=block(width:100%,inset:12pt,radius:4pt,fill:light,[#label[#tag]#v(5pt)#body])
#let tag(t)=block(above:0pt,below:7pt,label(t))
#let tab(cols,..cells)=block(width:100%,above:9pt,below:8pt,[
#set text(size:11.5pt)
#table(columns:cols, stroke:none, inset:(x:8pt,y:6pt),
fill:(x,y)=>if y==0 {navy} else if calc.odd(y){rgb("#edf2f5")},
..cells.pos().enumerate().map(((i,cell))=>if i < cols.len(){text(fill:white,weight:"bold",cell)}else{cell}))
])
#let sign(x)=box(width:12mm,height:10mm,radius:3pt,fill:if x==1 {light} else {rgb("#faede7")}, align(center+horizon,text(size:17pt,weight:"bold",fill:if x==1 {teal} else {rust},if x==1 {"+"} else {"−"})))
#let signs(arr)=align(center,grid(columns:arr.len(),gutter:4pt,..arr.map(sign)))
#tag[01    THE GAME]
#text(font:sans,weight:"bold",size:30pt)[Why 128 readings can tell#linebreak()you as little as one]
#v(12pt)
Imagine a robot with two buttons. One is correct. Press it and you lose nothing. Press the wrong one and you lose a point. You get 128 turns, and the correct button stays the same until the game resets.

Your old sensor pointed to the correct button. The replacement looks identical, but someone may have wired it backwards. You can watch the new sensor during practice. You cannot see the score.

#signs((1,1,1,1,1,1,1,1))
#align(center,aside[The first eight readings of one game. The other 120 look the same.])

== Which button would you press?
A positive reading could mean that the positive button is correct. It could also mean that the negative button is correct and the sensor is reversed. Watching the same light longer cannot resolve those possibilities.

You do have one clue. Over many games the positive button is correct five times out of eight, on average. If a fresh game starts and the sensor lights up positive again, that adds evidence for normal wiring. The game gives you a new draw each time you reset.

#boxnote[TRY IT BEFORE READING ON][You can collect 128 readings in one game or one reading in each of eight games. Which would you choose to learn the wiring? Keep your answer in mind. On page 3 you can calculate the risk of each choice.]

== How to use this guide
Pages 2–4 build the proof from this game. Pages 5–6 show where that proof stops working and why a common fitting method can fail for another reason. Pages 7–8 connect the simulations to the code and give you a way to check your understanding.

#aside[This study guide explains a follow-up to Mahajan, Pacchiano and Zhang’s #link("https://arxiv.org/abs/2611.23081")[Learning to Undo]. The button game illustrates our construction. It is separate from their benchmark experiments. Under human oversight, AI tools (NeoHorse 1 9B GGUF and Qwen 3.5 4B GGUF) helped with writing and parts of the mathematical analysis.]

#pagebreak()
#tag[02    FROM THE GAME TO THE PAPER]
= What exactly are we undoing?

A *policy* is a rule for choosing an action from what the robot sees. On the old sensor the rule was simple. Press the button the sensor indicates. We want to reuse that policy, so we put a small translator in front of it. The paper calls this translator an *undo map*.

#align(center,grid(columns:(1fr,auto,1fr,auto,1fr),gutter:6pt,align:horizon+center,
block(width:100%,fill:rgb("#edf2f5"),inset:10pt,[Target reading#linebreak()$y=+1$]),[$arrow.r$],
block(width:100%,fill:light,inset:10pt,[Undo reversal#linebreak()$s y=-1$]),[$arrow.r$],
block(width:100%,fill:rgb("#edf2f5"),inset:10pt,[Old policy#linebreak()Press $-1$])))
#aside[Here the wiring is reversed. Multiplying by −1 a second time restores the original sign.]

#tab((.85fr,2.3fr,1.65fr),[Symbol],[Meaning],[In this game],
[$z$],[Actual state],[Correct button],
[$s$],[Fixed wiring across games],[Normal +1 or reversed −1],
[$y=s z$],[Reading the agent receives],[What lights up],
[$a$],[Action selected by the agent],[Button pressed],
[$n$],[Number of training games],[8 independent starts],
[$H$],[Horizon, or turns per game],[128 in our illustration],
[$b$],[Bias in the starting state],[5/8 − 3/8 = 1/4])

== Where does reinforcement learning enter?
A reward tells an agent how well its action worked. A return adds the rewards over a game. The best possible return here is zero. Each mistake reduces it by one. The *value* of a policy is its expected return. Its loss is the gap from the best possible value.

The reward formula in the paper is $(a z-1)/2$. If the signs match, their product is one and the reward is zero. Otherwise their product is negative one and the reward is −1. After this turn an optimal player can always choose correctly. So the best possible future reward sums to zero, and the optimal action value $Q^*$ equals the immediate reward.

#boxnote[THE RULE THAT MATTERS][The scorekeeper can measure performance. The fitted policy gets only the reading and the turn number. If it could see the first score and change its strategy, it could solve the game in one move. Try that on page 5.]

#pagebreak()
#tag[03    THE EXACT CALCULATION]
= Why does the error come to 24.30%?

Here is one possible set of eight training games. Each tile is the first reading after a fresh reset. Imagine seeing each tile repeated 128 times.

#signs((1,-1,1,1,-1,1,-1,1))
#align(center,aside[Five positive readings and three negative ones. Which wiring is more likely?])

With normal wiring, the chance of this particular order is $(5/8)^5 (3/8)^3$. With reversed wiring it is $(3/8)^5 (5/8)^3$. Divide the first by the second. Most factors cancel, leaving $(5/3)^2=25/9$. This sequence is about 2.78 times as likely under normal wiring.

The same cancellation works for every sequence. Each extra positive contributes a factor of $5/3$ and each negative contributes $3/5$. If both wirings are equally plausible at the start, follow the majority. Flip a fair coin on a tie.

== Count all the ways to be wrong
Assume normal wiring. Let $J$ count positive readings. The chance of exactly $j$ positives is the chance of one such sequence multiplied by how many orders it can appear in. Python’s `comb(8, j)` counts those orders.

#block(fill:rgb("#edf2f5"),inset:10pt,width:100%,[
#set text(size:10.7pt)
```python
from math import comb
from fractions import Fraction as F

def chance(j):
    return comb(8, j) * F(5, 8)**j * F(3, 8)**(8-j)

wrong = sum(chance(j) for j in range(4))
risk = wrong + chance(4)/2
print(risk, float(risk))  # 127413/524288  0.24302101135253906
```
])
A strict minority contributes 13.74 percentage points. Half the tie probability adds 10.56 points. Reversing the wiring flips all the signs and gives exactly the same error rate. No rule can improve its worse case without also beating the best possible average over the two wirings. That is why the majority rule is *minimax* here.

#boxnote[ANSWER TO PAGE 1][One game gives one draw. Following that single reading when guessing the wiring is wrong 3/8 of the time, or 37.5%. Eight games reduce this to 24.30%. Even 128 copies of the first draw leave the one-game risk at 37.5%.]

#pagebreak()
#tag[04    HOW THE COUNTEREXAMPLE WORKS]
= What if the robot never guesses the wiring?

A clever robot might skip the wiring question and go straight to choosing actions. To prove the claim, we need to cover that robot too. Here is the key trick. Read its strategy as evidence of what it thinks the wiring is.

== Put the same policy in two worlds
Feed it the positive reading for all 128 turns. Suppose the policy would choose the positive button 90 times on average. Keep the policy fixed and change only the wiring.

#tab((1.3fr,1fr,1fr,1fr),[World],[Reading],[Correct button],[Expected loss],
[Normal],[+1],[+1],[128 − 90 = 38],
[Reversed],[+1],[−1],[90])
The strategy favours normal wiring. If that guess is wrong, the policy loses 90 points. Replace 90 by any number $m$ from 0 to 128. The two losses are $128-m$ and $m$. If you guess the world with the smaller loss and get it wrong, the actual loss must be at least 64. A tie gives 64 in both worlds.

This converts any good policy into a way to guess the wiring. Page 3 proves that every guessing rule fails at least 24.30% of the time in at least one world. In that world, at least that fraction of training runs therefore produce a policy with a worst-start expected loss of 64 or more.

#boxnote[WHAT THE PERCENTAGE MEANS][Imagine retraining the robot many times using eight new games each time. Count how often the fitted policy has a large expected loss at some starting state. This differs from counting wrong button presses during one game.]

== What happens if we average over starting states?
Both readings occur at least 3/8 of the time in either world. For each reading, a button that works in one world fails in the other. Summing over both readings gives a combined expected loss across worlds of at least $2 times (3/8) times 128=96$. A wrong guess now implies a loss of at least 48. The same 24.30% lower bound on training failures applies, potentially in a different world.

The manuscript also gives 21.66%. That number answers a different question. A player trying to minimise average mistakes under equal prior odds can use the current reading as one more draw. The optimal expected fraction of wrong actions then equals the nine-draw testing error.

#pagebreak()
#tag[05    READING THE ORIGINAL THEOREM]
= Why does this challenge the paper?

Open #link("https://arxiv.org/pdf/2611.23081#page=7")[Theorem 3.6 on page 7] of the BU paper. The symbols make more sense if you start with a prediction. Hold the number of training games fixed and make every game four times longer. How quickly can the worst loss grow?

#tab((1.7fr,1fr,1fr,1fr),[Quantity],[128 turns],[512 turns],[2,048 turns],
[Square root of $H$],[11.31],[22.63],[45.25],
[Half of $H$],[64],[256],[1,024])
#aside[The first row illustrates a growth rate. It omits constants and other factors in the theorem. It is not a numerical prediction of the allowed loss.]

With the other parameters fixed, the advertised bound grows roughly like the first row, up to logarithms. Our guaranteed loss threshold grows like the second. Eventually half the horizon exceeds any fixed multiple of the square root times a fixed power of a logarithm. The theorem allows a 10% failure probability in this example. Our lower bound is over 24%. Both claims cannot hold for arbitrarily large horizons under these rules.

== Did we break an assumption?
The paper requires the expected measurements to span enough directions. It encodes a target reading and an action as a pair of numbers proportional to $(1,a y)$. With normal wiring, the average pairs for the two actions are proportional to $(1,1/4)$ and $(1,-1/4)$. Neither is a multiple of the other. They span the plane. This is what *full rank* means here.

Multiply each pair as a column by its own row. Average the resulting tables for a balanced sequence of buttons. The cross terms cancel. Including the paper’s scaling gives $Sigma=mat(1/2,0;0,1/32)$. Its smaller eigenvalue, $1/32$, stays positive as games get longer. So the paper’s coverage test passes. A single game still provides only one random sign.

#boxnote[HOW TO DISPROVE A BROADER VERSION][Try the positive button once. If you see a score of zero, keep pressing it. If you see −1, switch. You lose at most one point. This strategy uses score feedback that the fitted policy in the theorem cannot use. A paired reading from the old and new sensors would also settle the wiring immediately.]

Here 116 is the first even horizon that meets the printed sample condition. The hidden constant in the rate prevents us from naming the first horizon where the guarantee fails. The number 128 makes the example concrete.

#pagebreak()
#tag[06    THE SECOND WAY A FIT CAN FAIL]
= What if every reading is fresh?

Change the game. Before each turn a new correct button is drawn. With this change, repeated readings really can teach us more. In the original sign experiment, eight games of 16 turns now give 128 independent signs.

#let barrow(name,value,size)=grid(columns:(36mm,1fr,17mm),column-gutter:6pt,align:horizon,
 text(size:11pt,name),block(width:100%,fill:rgb("#edf2f5"),height:10pt,block(width:size,fill:teal,height:10pt)),align(right,text(size:11pt,weight:"bold",value)))
#block(width:100%,inset:10pt,stroke:0.6pt+rgb("#c6d9d6"),radius:4pt,[
#label[CHANCE OF GUESSING THE WIRING WRONG]
#v(9pt)
#barrow("Never refresh","24.30%",97.2%)
#v(7pt)
#barrow("25% per step","10.16%",40.64%)
#v(7pt)
#barrow("Always refresh","0.21%",0.84%)
#v(6pt)
#aside[Exact optimal errors, rounded. A refresh draws again. The new sign may match the old one. The agent cannot see when a refresh happens.]
])

== A different game exposes a fitting mistake
One reviewer asked whether independent readings automatically fix the method used to estimate the map. Here is why they may fail to do so.

Suppose you know a typical source measurement for each button. You train a linear model to predict that average from individual noisy target readings. *Least squares* chooses the coefficients that minimise the sum of squared prediction errors. The most accurate way to predict a group average can be to downweight readings that vary within the group. That can discard exactly the information needed to choose the right button on an individual turn.

In the paper’s second example the positive button is correct 3/4 of the time. Each mistake costs half a point. Two common fitting procedures eventually recommend the positive button every time when trained with eight paths and increasingly long games. Their expected loss is $H times 1/4 times 1/2 = H/8$. Someone who knows how to read the sensor could play perfectly. Here the fitting method is at fault.

#boxnote[WHAT THE PROPOSED REPAIR DOES][First group measurements along known patterns in the source, such as the two action types. Average the noise along those patterns before fitting the inverse. Section 5 bounds the resulting error when the patterns cover the relevant directions and the map works at each state. Grouping cannot turn copies of one sign into fresh evidence.]

#pagebreak()
#tag[07    FROM A PROOF TO A SIMULATION]
= Could a robot tell when to stop?

Picture a pendulum swinging on a motor. You want it upright. Its angle sensor has been rotated by an unknown amount and jitters slightly. Its speed reading is missing. You can apply a fixed sequence of motor commands and watch the angle for 16 frames before deciding whether to reset.

== How the neural rule works
+ *Remove the offset temporarily.* If two readings are 70° and 74°, their difference is 4°. Adding 30° to both leaves that difference unchanged. The code handles wraparound so that 359° to 1° is a change of 2°.
+ *Use motion to recognise the starting angle.* A network trained in the original simulator sees motion relative to the first frame. Gravity makes the movement depend on where the pendulum started. The predicted correction and the first observed angle give one vote for the sensor offset.
+ *Choose whether to collect another vote.* A second network assigns more weight to paths that tend to be accurate. Stop when the total weight reaches a threshold or after eight paths. Tune on separate simulations before scoring fresh trials.

#tab((2.3fr,1fr,1fr),[Comparison],[Mean resets],[Error rate],
[Original neural study],[1.70],[3.25%],
[Fresh test of the neural rule],[1.70],[3.40%],
[Fresh test using known physics],[1.65],[2.84%])
#aside[An error here means missing the offset by more than 0.1 radians, about 5.73°. The original study used 81,920 trials. Only the bottom two rows share the same 20,480 fresh trials.]

The neural rule beat advance budget choices using the same estimator at equal or lower mean cost. A reviewer changed the estimator. Their alternative uses known equations of motion, choosing one path 35% of the time and two otherwise. Its expected cost is $0.35 times 1+0.65 times 2=1.65$. It performed better on average in this test at one fixed rotation. Several individual schedules were cheaper with the neural rule.

#boxnote[WHY THE CONTROL SCORE STILL MATTERS][On a two-joint robot, a controller using changes in angle could ignore constant sensor offsets. With and without correction it earned identical returns on all 256 tested starts. A more accurate sensor estimate helps only if the controller can use it.]

#pagebreak()
#tag[08    A HANDS-ON READING PLAN]
= Can you defend the result yourself?

Open the project folder in a terminal with the Python environment active. The checks below read local code and data. Run the small ones before trying the full experiment.

#tab((1.05fr,2.9fr),[Time],[What to do],
[5 minutes],[Run the Python example on page 3. Remove the tie term. Explain the drop from 24.30% to 13.74%.],
[10 minutes],[Open `experiments/test_referees.py`. Find `test_persistent_fits`. Each eight-sign string gets its own likelihood. Explain why the 256 strings cannot all get equal weight.],
[10 minutes],[Run `python experiments/test_referees.py -v`. In the independent-frame test, compare 10 and 11. They count readings averaged per predictor. Find where the score gap changes sign.],
[10 minutes],[Open `results/challenge.csv`. Use the final row to compute the physical model’s risk as $(0.35 times 1511+0.65 times 82)/20480$. Compare with $696/20480$.])

== Three questions to answer without looking
+ Why does changing buttons during training help the coverage test without teaching you the wiring?
+ What would convince you that the counterexample does not apply to a particular experiment?
+ Can the physics comparison overturn the exact 24.30% result?

#boxnote[CHECK YOUR ANSWERS][*1.* Switching actions flips one coordinate of the feature vector. The same hidden draw still determines every reading in the game.

*2.* Look for paired observations, a fresh independent start at every time, or deployment that learns from rewards. Each changes the available evidence.

*3.* The 24.30% is a mathematical result for the persistent two-button game. The pendulum has changing angles, known dynamics and a different definition of failure. The physics comparison narrows the claim about the neural method.]

== What you can honestly say
The study identifies a gap between having varied actions and getting independent evidence. Three AI agents challenged the draft. Their objections led to a more precise proof and a stronger experimental baseline. Publication priority has not been established.

#aside[The accompanying manuscript lists the original sources. See the internal AI review and the responses to its objections in `docs/revision.md`.]
