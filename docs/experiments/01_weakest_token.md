# Experiment 1: The weakest token of a greedy response

**Question.** Given a prompt and the greedy response of a model, at which step does an
alternative token become reachable first as temperature rises, and at which temperature
exactly?

**Answer in short.** Under relative min-p applied after temperature, every token has an exact
threshold temperature, computed in closed form from one greedy pass:

$$T^*_j = \frac{z_{\max} - z_j}{\ln(1/m)}$$

The weakest token is the step with the smallest gap between its two highest logits. Below its
threshold, the greedy response is the only reachable response. Section 4 extends
reachability to the probability of each response as an exact function of temperature.

| | |
| --- | --- |
| Code | `src/tokenspace/thresholds.py`, `src/tokenspace/experiments/weakest_token.py` |
| Config | `configs/weakest_token.yaml` |
| Run | `uv run tokenspace-weakest` |
| Tests | `tests/test_thresholds.py` |

## 1. Setting

At each generation step the model produces logits $z \in \mathbb{R}^V$ over the vocabulary.
Sampling at temperature $T > 0$ uses

$$p_j(T) = \frac{\exp(z_j / T)}{\sum_k \exp(z_k / T)}.$$

**Relative min-p** with parameter $m \in (0, 1)$ is applied after temperature. It keeps the
tokens whose probability is at least a fraction $m$ of the most probable token's:

$$A(T) = \{\, j : p_j(T) \ge m \cdot \max_k p_k(T) \,\}.$$

The sampler draws only from $A(T)$, renormalised. A token is called **reachable** (admissible)
at temperature $T$ if it is in $A(T)$.

Without truncation, every token has positive probability at any $T > 0$, so "reachable" would
be trivial. The truncation rule is what makes reachability a sharp, temperature-dependent
property.

## 2. Why each token becomes reachable at exactly one temperature

**Step 1: the normaliser cancels.** Temperature divides all logits by the same positive number,
so the most probable token is the argmax of $z$ for every $T$. The ratio to it is

$$\frac{p_j(T)}{p_{\max}(T)} = \frac{\exp(z_j/T)}{\exp(z_{\max}/T)} = \exp\!\left(\frac{z_j - z_{\max}}{T}\right).$$

The sum over the vocabulary has dropped out. Whether token $j$ is kept depends only on its own
logit gap $\Delta_j = z_{\max} - z_j \ge 0$, not on the rest of the distribution.

**Step 2: solve the condition for T.** Token $j$ is in $A(T)$ iff

$$\exp\!\left(-\frac{\Delta_j}{T}\right) \ge m
\iff \frac{\Delta_j}{T} \le \ln\frac{1}{m}
\iff T \ge \frac{\Delta_j}{\ln(1/m)} =: T^*_j.$$

The division is valid because $\ln(1/m) > 0$ for $m \in (0, 1)$.

**Step 3: reachability is a half-line.** The set of temperatures at which $j$ is reachable is
$[T^*_j, \infty)$. Below $T^*_j$ the token is excluded; from $T^*_j$ on it stays included. There
is no window in which a token appears and disappears again, so "the temperature at which it
becomes reachable" is well defined and unique.

Special cases:
- The argmax has $\Delta = 0$, so $T^* = 0$: it is reachable at every temperature.
- Tokens tied with the argmax are also reachable at every temperature.
- $T^*_j$ grows linearly with the logit gap. A larger $m$ (stricter truncation) raises all
  thresholds by the same factor.

## 3. From one token to a whole response

Let $y_1, \dots, y_n$ be the greedy response and $z^{(t)}$ the logits at step $t$, computed with
the greedy prefix $y_{<t}$.

**The logits do not depend on T.** Temperature acts only on the sampling distribution, not on
the forward pass. For a fixed prefix, the logits are the same at every temperature. One greedy
pass therefore gives everything needed for all temperatures at once.

**The greedy prefix is always reachable.** Each $y_t$ is the argmax at its step and has
$T^* = 0$. So step $t$ is actually reached at every temperature, and its alternatives are
reachable exactly from their own thresholds on.

**The first alternative at a step is the runner-up.** Among the alternatives $j \ne y_t$, the
smallest threshold belongs to the token with the second-highest logit. The threshold of step
$t$ is

$$T^*_t = \frac{g_t}{\ln(1/m)}, \qquad g_t = z^{(t)}_{(1)} - z^{(t)}_{(2)},$$

where $g_t$ is the gap between the two highest logits.

**The weakest token** is the step whose alternative opens first:

$$t^* = \arg\min_t g_t, \qquad T^*_{\text{seq}} = \frac{g_{t^*}}{\ln(1/m)}.$$

This gives a precise statement:
- **For $T < T^*_{\text{seq}}$**, every step admits only the greedy token. The min-p sampler
  is deterministic and always reproduces the greedy response.
- **At $T = T^*_{\text{seq}}$**, the first alternative becomes reachable, at step $t^*$.
- **The branch it opens is reachable from that point on.** The response that forces the
  alternative at step $t^*$ and then continues greedily is reachable for all
  $T \ge T^*_{\text{seq}}$. Every token after the fork is the argmax of its own step, so it has
  $T^* = 0$.

**The ranking does not depend on m.** All thresholds share the factor $1/\ln(1/m)$. Which step
is weakest, and the order of all decision points, is determined by the logit gaps alone. The
choice of $m$ only rescales the temperature axis.

## 4. From reachability to probability

Sections 2 and 3 say *when* a response becomes possible. This section extends them to *how
likely* it is at each temperature. It builds on the same two facts: thresholds are half-lines,
and logits along a fixed path do not depend on $T$.

> **Status:** derivation only, not yet implemented. Planned as the next experiment (Section 9).

### 4.1 Probability of a response under the min-p sampler

At step $t$, with admissible set $A_t(T)$ and logit gaps $\Delta_{t,j} = z^{(t)}_{\max} - z^{(t)}_j$,
the sampler draws from the truncated, renormalised distribution

$$q_t(j; T) = \frac{\mathbb{1}[j \in A_t(T)]\, \exp(-\Delta_{t,j}/T)}{\sum_{k \in A_t(T)} \exp(-\Delta_{t,k}/T)}.$$

Shifting all logits by $z_{\max}$ does not change the softmax, which is why only the gaps appear.
A response $y = (y_1, \dots, y_n)$, ending in an end-of-sequence token or at the length limit,
has probability

$$P(y \mid T) = \prod_{t=1}^{n} q_t(y_t; T),$$

where $q_t$ is computed from the logits $z^{(t)}$ given the prefix $y_{<t}$.

### 4.2 Reachability is the support of this distribution

$P(y \mid T) > 0$ iff every token of $y$ is admissible at its step, that is, iff
$T \ge T^*_{t, y_t}$ for all $t$. Each condition is a half-line, so their intersection is one
too. Every response therefore has an **entry temperature**

$$T_{\text{entry}}(y) = \max_t T^*_{t, y_t}, \qquad P(y \mid T) > 0 \iff T \ge T_{\text{entry}}(y).$$

Reachability, as computed in Sections 2 and 3, is exactly the support of the response
distribution, and probability is the weight on that support. Examples:
- The greedy response has $T_{\text{entry}} = 0$.
- The branch from the weakest token (runner-up at $t^*$, greedy afterwards) has
  $T_{\text{entry}} = T^*_{\text{seq}}$, since every token after the fork is an argmax.

### 4.3 One forward pass per path serves all temperatures

The logits $z^{(t)}$ along a fixed path depend only on the prefix, not on $T$. One
teacher-forced pass over $y$ therefore gives $P(y \mid T)$ as an exact function of $T$ on the
whole axis. A grid sweep would instead need a new analysis per grid point. Only tokens that can
become admissible below a maximum temperature $T_{\max}$ enter $q_t$, which are those with
$\Delta_{t,j} \le T_{\max} \ln(1/m)$. Storing these per step is enough.

### 4.4 Shape of the probability curves

**Piecewise smooth with known breakpoints.** $A_t(T)$ changes only at the thresholds
$T^*_{t,j}$. Between two consecutive thresholds along the path, every $q_t$ is a softmax over
a fixed set and is smooth in $T$. The breakpoints of $P(y \mid T)$ are therefore known exactly:
the thresholds of all tokens that are candidates at some step of $y$.

**Jumps at the thresholds.** A token does not enter with probability zero. At $T = T^*_{t,j}$
its ratio to the argmax is exactly $m$, so

$$q_t(j; T^*_{t,j}) = \frac{m}{\sum_{k \in A_t(T^*_{t,j})} \exp(-\Delta_{t,k}/T^*_{t,j})} \ge \frac{m}{|A_t(T^*_{t,j})|} > 0.$$

At the same temperature, the other admitted tokens lose probability by a jump. $P(y \mid T)$ is
therefore discontinuous at breakpoints and right-continuous, because the min-p condition is
inclusive. This is a property of min-p truncation, not of the model. Pure temperature sampling
gives continuous curves.

**The greedy response loses probability monotonically.** For the argmax $g$ of step $t$,

$$q_t(g; T) = \Bigl(1 + \sum_{k \in A_t(T),\, k \ne g} \exp(-\Delta_{t,k}/T)\Bigr)^{-1}.$$

Each term $\exp(-\Delta_{t,k}/T)$ with $\Delta_{t,k} > 0$ increases with $T$, and new tokens only
add terms. So $q_t(g; T)$ is non-increasing in $T$, and so is
$P(\text{greedy} \mid T) = \prod_t q_t(y_t; T)$. It equals 1 for $T < T^*_{\text{seq}}$ and
first drops, by a jump, at $T^*_{\text{seq}}$.

**Other responses are not monotone in general.** The branch from the weakest token is 0 below
$T^*_{\text{seq}}$ and jumps up there. As $T$ grows further, its runner-up token gains relative
to the argmax, while further alternatives take mass at every step. The curve can rise and then
fall.

### 4.5 Nested reachable sets: explore once at the maximum temperature

Let $R(T) = \{y : T_{\text{entry}}(y) \le T\}$ be the set of responses reachable at $T$. Since
entry temperatures are fixed numbers,

$$T_1 \le T_2 \implies R(T_1) \subseteq R(T_2).$$

The same holds for prefixes: the tree of reachable prefixes at $T$ is a subtree of the tree at
any $T_{\max} \ge T$. This gives the exploration scheme:

1. Expand the tree of prefixes reachable at $T_{\max}$, branching at each node only on tokens
   with $\Delta \le T_{\max} \ln(1/m)$. Each node costs one forward pass with a forked KV cache.
2. Store the candidate logits at each node.
3. For any $T \le T_{\max}$, evaluate the tree without further forward passes. Edges with
   $T^* > T$ drop out, and each leaf gets $P(y \mid T)$ from Section 4.1.

One exploration covers the whole interval $[0, T_{\max}]$. Approaches that sweep a grid
multiply the cost by the number of grid points and leave the behaviour between grid points
unknown. This scheme is exact everywhere on the interval.

### 4.6 Sound bounds when the tree is too large

The reachable tree can grow exponentially with the response length, and min-p does not bound
the branching factor: an argmax with small probability can admit many tokens. Exploration may
therefore stop with a frontier $F$ of unexpanded prefixes. The probability of a prefix is
defined like that of a response, as the product over its steps, so at every $T$

$$\sum_{y \in L} P(y \mid T) + \sum_{f \in F} P(f \mid T) = 1,$$

where $L$ is the set of completed responses. The unexplored mass
$U(T) = \sum_{f \in F} P(f \mid T)$ is known exactly. For a property $\varphi$ of responses,
such as "the answer is 42", this gives a guaranteed interval at every temperature:

$$\sum_{y \in L,\, \varphi(y)} P(y \mid T) \;\le\; P(\varphi \mid T) \;\le\; \sum_{y \in L,\, \varphi(y)} P(y \mid T) + U(T).$$

This corresponds to the sound bounds of BEAVER (Section 3.3.4 of the related work), with one
difference: the bounds hold as functions over a temperature interval, not for one fixed
decoding configuration.

## 5. Approach

For each prompt in the config, the experiment:

1. **Runs a greedy pass** with `StepwiseGenerator`: one forward pass per token with the KV
   cache, keeping the full float32 logits of every step.
2. **Computes decision points.** For each step: the greedy token, the runner-up, the logit
   gap $g_t$ and the threshold $T^*_t$ (`thresholds.decision_points`).
3. **Selects the weakest token**, the decision point with the lowest $T^*_t$. On ties, the
   earliest step is chosen.
4. **Verifies the result iteratively.** It sweeps temperature over a grid (default 0.01 to 5.0
   in 500 steps). At each grid point it applies temperature and min-p with the same decoding
   code the sampler uses, and records the first temperature at which the runner-up is
   admitted. The closed form must lie between that grid point and the one before it. This is
   the "increase T until the token appears" approach, used here only to check the exact one.
5. **Expands the branch.** It forces the runner-up at the weakest step, continues greedily,
   and records the response that becomes reachable above $T^*_{\text{seq}}$.

Output per run: `outputs/weakest_token/<date>/<time>_<model>/weakest_token.json` with, per
prompt, the greedy completion, all decision points, the weakest one, the sweep check and the
branch completion. The resolved config is saved alongside it in `.hydra/`.

```bash
uv run tokenspace-weakest                                  # GPT-2, min_p = 0.1
uv run tokenspace-weakest model=qwen2.5-0.5b-instruct min_p=0.05
uv run tokenspace-weakest -m min_p=0.01,0.05,0.1,0.2       # sweep m
```

## 6. Verification

- **Closed form against the decoding code** (`test_closed_form_matches_decoding_code`). For
  random logits and $m \in \{0.01, 0.1, 0.5\}$, each of the 19 strongest alternatives is
  rejected at $0.999\,T^*$ and admitted at $1.001\,T^*$.
- **Sweep check** in every run. The grid result agrees with $T^*$ up to the grid resolution.
- **Weakest token and branch** (`test_weakest_is_smallest_gap_and_branch_diverges`). The
  weakest step has the smallest top-1/top-2 gap. The branch shares the greedy prefix up to
  that step and differs exactly there.
- **Stepwise inference** (`tests/test_stepper.py`). Greedy stepping reproduces Hugging Face
  `generate()`, and the recorded logits match a full forward pass.

## 7. First results

GPT-2 small, $m = 0.1$, at most 32 new tokens (run of 2026-12-08):

| Prompt | Weakest step | Greedy → alternative | Gap $g_{t^*}$ | $T^*_{\text{seq}}$ | Sweep check |
| --- | --- | --- | --- | --- | --- |
| "The capital of France is" | 6 | `,` → `.` | 0.0072 | 0.0031 | consistent |
| "Question: What is 17 + 25?\nAnswer:" | 9 | ` a` → ` you` | 0.145 | 0.063 | consistent |

In the first prompt, the comma after "the capital of the French Republic" turns into a full
stop at $T \approx 0.003$. The continuation then changes completely ("… The French Republic is
the largest state in the world …"). Both thresholds are very low: GPT-2's greedy path contains
near-ties, so almost any non-zero temperature opens a branch. These are illustrations of the
pipeline, not findings.

## 8. Scope and limitations

- **Truncation rule.** The closed form holds for relative min-p after temperature. Other rules
  behave differently:
  - **Top-k** does not depend on temperature, since temperature preserves the order of the
    logits.
  - **Top-p** depends on the whole distribution, so there is no closed form. Because
    $p_{\max}(T)$ decreases monotonically in $T$, the threshold is still exact by
    one-dimensional root finding.
  - **Plain temperature sampling** has no threshold: every token is reachable at any
    $T > 0$.
- **Greedy responses only.** For an arbitrary given text whose tokens are not all argmax, the
  text itself is unreachable below some temperature. Its decision points then need a
  different definition. The code rejects such traces.
- **Reachability, not probability.** The experiment says when a branch becomes possible, not
  how likely it is at a given temperature. Section 4 derives the extension; it is not
  implemented yet.
- **Numerical sensitivity.** Gaps of the order of $10^{-2}$ and below are in the range where
  greedy decoding itself can flip between hardware setups (Yuan et al., 2025). Logits are kept
  in float32, and model revisions should be pinned for final experiments.

## 9. Next steps

1. **Probability curves for the greedy response and its branch.** $P(\text{greedy} \mid T)$
   needs no new forward passes, since the trace already keeps the full logits.
   $P(\text{branch} \mid T)$ needs one pass over the branch with full logits. Plot both with
   the breakpoints marked (Sections 4.1 to 4.4).
2. **Reachable tree up to $T_{\max}$.** Recursive expansion with `fork()`, limited to tokens with
   $\Delta \le T_{\max} \ln(1/m)$. Evaluate leaf probabilities for any $T \le T_{\max}$, and
   report exact unexplored mass and property bounds when expansion stops early (Sections 4.5
   and 4.6).
3. Add top-p via root finding, and compare the decision points across truncation rules.
4. Run on instruct models and larger prompt sets, and look at the distribution of thresholds.
