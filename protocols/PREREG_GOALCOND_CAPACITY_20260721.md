# Preregistration: capacity sweep for the G1 anomaly

Filed 2026-07-21, **before any swept score exists**. Diagnostic addendum to
`PREREG_PLACEYAW_GOALCOND_20260721.md`. Runner: `results_20260716/placeyaw_capacity.py`.

## 1. What this is, and what it is not

The goal-conditioned control left one result unexplained and reported as such: the true-goal arm
G1 reached .1813 held-out BC success, **.152 below its own permuted-goal placebo** G0 (.3333),
despite sharing width, goal marginal and every other setting. The supplement names three candidate
explanations and excludes none:

- **(i) capacity** — four constant-per-timestep goal columns dilute the seven action columns that
  carry the temporal signal, and a `model_dim=8` encoder has little capacity to route around them;
- **(ii) overfitting** — with 200 labels the *true* pairing admits a spurious goal--label
  association that the permuted pairing cannot express;
- **(iii) variance** — seed noise at $n=16$.

This sweep is a **post-hoc diagnostic**, explicitly labelled as such. It is not a preregistered
confirmation, it does not enter the claim ledger as confirmatory evidence, and **no main-text claim
is strengthened by it**. The primary goal-conditioned result stands exactly as already reported.

## 2. Why the design can discriminate

Capacity is swept while the label budget is held fixed. The three candidates predict *opposite*
directions, so the sweep is informative whichever way it lands:

| candidate | prediction as capacity rises |
|---|---|
| (i) capacity | G1 improves and overtakes its matched placebo |
| (ii) overfitting | G1 degrades *further* relative to its matched placebo |
| (iii) variance | neither arm moves systematically; the G1--G0 gap wanders without trend |

This is the whole reason to run it: the failure modes separate rather than collapse into one
ambiguous outcome.

## 3. Design

Inherited unchanged from the goal-conditioned control and **not re-derived**: the 200 labelled
online rollouts (artifact `goalcond_online.npz`, already byte-identity-gated against the frozen
Demo-SCORE collection), the probed goal-column index, leave-one-checkpoint-out folds with seeds
700+fold, the 130-demonstration keep with `lexsort` tie-break, policy seeds 1--16, 30 evaluation
episodes per seed, and the archived certificate rates.

The **only** quantity that varies is encoder capacity.

| arm | input per step | `model_dim` | `dim_feedforward` |
|---|---|---|---|
| G0@8, G1@8 | as already run | 8 | 8 |
| G0@16, G1@16 | unchanged | 16 | 16 |
| G0@32, G1@32 | unchanged | 32 | 32 |

`num_heads=2`, `num_layers=2`, dropout .3, AdamW lr 1e-4 / wd .1, 200 epochs and best-held-out-loss
checkpointing are unchanged. `dim_feedforward` tracks `model_dim` so the sweep moves one axis, not
two. The placebo is swept **at matched capacity** at every level; a G1 gain that the matched
placebo also shows is a capacity effect, not a goal effect.

## 4. Endpoints and decision rule

**Primary (diagnostic).** The matched contrast $\delta(c) = \Delta_{G0@c} - \Delta_{G1@c}$, where
$\Delta$ is the paired per-seed certificate-minus-arm difference over the same 16 policy seeds. At
$c=8$ this is $+.300-(+.452) = -.152$: G1 sits below its placebo. 95% CIs by 100,000-resample
paired-seed bootstrap, seed 20260721; two-sided exact sign tests on nonzero differences; ties
excluded from the sign test and retained in the bootstrap.

**Pre-declared reading, fixed before any swept score exists:**

- $\delta(c)$ rises toward or above zero as $c$ grows $\rightarrow$ **(i) capacity supported**. The
  supplement's anomaly paragraph is rewritten to name capacity as the identified cause.
- $\delta(c)$ falls further below zero as $c$ grows $\rightarrow$ **(ii) overfitting supported**;
  reported as the identified cause, with the note that early stopping on the held-out fold did not
  prevent it.
- $|\delta(c)|$ shows no monotone trend and every level's CI covers $\delta(8)$ $\rightarrow$
  **(iii) variance not excluded**; the anomaly stays unexplained and the supplement says so.
- Any other pattern $\rightarrow$ reported as indeterminate. No post-hoc re-reading of the boundary.

**Secondary, descriptive only:** per-arm BC success and $\Delta$ against the certificate, selection
purity against the .50 base rate, and per-fold held-out AUROC at each capacity.

## 5. What this cannot settle

It sweeps one axis. Label budget, the train/score distribution mismatch (curator trains on
policy-checkpoint rollouts and scores planner-executed demonstrations), architecture family, and
the corruption family are all held fixed and remain confounded with each other. A capacity result
therefore explains the *anomaly*, not the headline deficit: even at $c=8$ every goal-conditioned
arm failed the preregistered support threshold, and nothing in this sweep can change that.

## 6. Integrity

The frozen `placeyaw_goalcond.py` is **not edited** — its SHA-256 is recorded inside the existing
artifacts. The sweep runs from a separate runner that imports it and overrides only the classifier
constructor. Re-running the already-executed $c=8$ arms is not required; their archived
evaluations are reused verbatim as the sweep's baseline level.
