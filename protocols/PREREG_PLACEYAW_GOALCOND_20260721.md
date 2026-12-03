# Preregistration: goal-conditioned curator control for PlaceAtYaw

Filed 2026-07-21, **before any goal-conditioned score exists**. Governs
`results_20260716/placeyaw_goalcond.py`. Parent protocol:
`PREREG_PLACEYAW_DEMOSCORE_20260721.md` (official Demo-SCORE arm, already executed:
BC success .3125, selection purity .346, certificate advantage +.321 [+.221,+.423], 16/16 seeds).

## 1. What this control is for

The paper claims the official Demo-SCORE comparator loses **because its interface omits the
variable in which the failure lives** (the per-episode goal), not because it is under-budgeted.
Two reviewers independently flagged that this claim is not separable from the trivial alternative
— *the comparator simply was not given the goal, so the task was unsolvable for it* — without a
comparator that **is** given the goal at the same label budget.

This control decides between:

- **H_interface** — the deficit is the interface. Given the goal, a learned curator at the same
  200-label budget substantially closes the gap to the zero-label certificate.
- **H_budget/H_task** — the deficit is not (only) the goal. A goal-conditioned curator at the same
  budget still loses by about the same margin.

**H_budget is a live outcome and it damages the paper's current framing.** If it occurs, §5.3's
interface reading is not supported by this control and must be narrowed to "the official
trajectory-only interface loses", with the interface *explanation* reported as untested. That
revision is committed to here, before any score exists.

## 2. Population, held fixed

Everything is inherited unchanged from the parent protocol and is **not** re-selected:

| item | frozen value |
|---|---|
| demo pool | 260 executed PlaceAtYaw demonstrations, tag `full` |
| online labels | the same 200 rollouts, 4 BC checkpoints (25/75/150/300), 50 each |
| label budget | 200, identical across all arms |
| CV | leave-one-checkpoint-out, 4 folds, seeds 700+fold |
| selection size | top K=130 by mean fold score, `lexsort` tie-break unchanged |
| policy seeds | 1..16, 30 eval episodes each |
| certificate rates | archived `placeyaw_bc_ee_full.json` + `_s9_16.json`, not re-run |
| classifier | official `TransformerClassifier` at commit `b82a5ec`, models.py SHA-256 `37E3F724...` |
| architecture | model_dim 8, heads 2, layers 2, dropout .3, dim_feedforward 8, 200 epochs, AdamW lr 1e-4 wd .1 |

The **only** quantity that varies across arms is the per-timestep input vector.

## 3. Arms

Let `a_t` be the 7-dim action and `g = [gx, gy, cos(goal_yaw), sin(goal_yaw)]` the goal encoding,
broadcast to every timestep.

| arm | input per step | dim | role |
|---|---|---|---|
| `official` | `a_t` | 7 | archived reference (not re-run) |
| `G0` | `a_t ⊕ g_perm` | 11 | **placebo**: goal from a different episode (fixed derangement, seed 20260722) |
| `G1` | `a_t ⊕ g` | 11 | **primary**: the targeted interface fix |
| `G2` | `o_t ⊕ a_t` | obs_dim+7 | generous upper bound; `o_t` already contains `g` |

`G0` exists because `G1` also widens the input by four columns. Without it, a gain could be input
width or extra embedding parameters rather than goal information. **`G0` is predicted to behave
like `official`.** If `G0` closes the gap as much as `G1`, the effect is capacity, not the goal,
and no interface conclusion is drawn.

### 3.1 Input scaling (declared before any score exists)

Actions are clipped to `[-1,1]` at rollout time and the goal encoding is `O(1)`, so `G0` and `G1`
are fed **raw**, exactly as the official arm is fed raw actions. The primary comparison is
therefore matched in every respect except the four goal columns.

`G2` ingests raw state, whose columns carry arbitrary physical scale (joint angles, velocities,
poses). Fed raw into a `model_dim=8` encoder it could fail for a scaling reason that would be
indistinguishable from an uninformative interface. `G2` inputs are therefore standardised
per-column using mean/std fit on the **online trajectories only** and reused verbatim for the
demonstrations. This is a disclosed asymmetry: `G2` is a generous upper bound and is *not* width-
or pipeline-matched to any other arm. No conclusion rests on `G2` versus `G1` magnitudes; `G2`
enters the decision rule only through the threshold in §4.

## 4. Endpoints and decision rule

**Primary endpoint.** Paired per-seed difference `Δ_G1 = certificate − G1` in held-out BC success
over the same 16 policy seeds; 95% CI by 100,000-resample paired-seed bootstrap (seed 20260721);
two-sided exact sign test on nonzero differences. Ties (exact equality of two /30 rates) are
excluded from the sign test and retained in the bootstrap, as in the parent protocol.

**Preregistered directional prediction (stated before any score exists).** Under H_interface I
predict `Δ_G1 < +.16`, i.e. the goal-conditioned arm closes **at least half** of the archived
`+.321`. I additionally predict the ordering `Δ_G2 ≤ Δ_G1 < Δ_G0 ≈ Δ_official`.

**Two-sided reporting rule.** Branches are evaluated in this fixed order and applied mechanically
by `verdict_for()` in the runner, whose hash is frozen with this document:

1. `Δ_G0 < +.16` → **confounded_by_capacity**. The placebo also closed the gap, so extra input
   width rather than goal information may carry the effect. **No** interface conclusion is drawn
   from any arm, and that is reported as the result.
2. `Δ_G1 < +.16` → **interface_supported**. §5.3 keeps the interface reading and gains a measured
   control.
3. `Δ_G2 < +.16` (with `Δ_G1` above threshold) → **interface_supported_requires_state**. The goal
   alone did not close the gap but the full observation interface did. The deficit is still the
   interface; §5.3 must then say the curator needs the *state in which the failure is expressed*,
   not merely the goal. This is a narrowing, and it is declared here rather than reasoned to
   afterwards.
4. `Δ_G1` and `Δ_G2` CIs both exclude zero **and** `|Δ_G1 − .321| ≤ .08` →
   **interface_not_supported**. H_budget/H_task; §5.3 is narrowed as stated in §1 and the abstract
   drops the causal clause.
5. otherwise → **indeterminate** at this sample size, with all intervals shown. No post-hoc
   reinterpretation of the boundaries.

**Secondary, descriptive only:** selection purity per arm (fraction of selected demonstrations that
are uncorrupted; official .346; the valid-pool base rate is the reference), per-fold held-out
AUROC, and the count of corrupted demonstrations in each arm's top-130.

## 5. Integrity controls

1. **Byte-identity re-collection.** Recording the goal per online rollout requires re-running
   `collect`. Reading `goal_xy`/`goal_yaw` consumes no RNG, so the rollouts must reproduce exactly.
   The runner **hard-stops** unless the re-collected `trajectories`, `labels`, `groups`, and
   `seeds` are byte-identical to the frozen `demoscore_online.npz`. A mismatch is reported as a
   determinism finding, and no arm is scored.
2. **Goal-index probe.** The four goal columns inside the flattened state observation are located
   by matching against `env.unwrapped.goal_xy`/`goal_yaw` at five seeds, asserted identical across
   seeds, and frozen into the artifact before any arm is built.
3. **Per-episode constancy.** Each demonstration's recovered goal must be constant across its
   timesteps (tol 1e-5) and satisfy `cos²+sin²=1` (tol 1e-5).
4. **No outcome leakage.** No arm reads `corrupt`, `succ`, `delta`, `yaw_err`, or `pos_err` of the
   demonstrations. Purity is computed only after selections are written. The runner asserts
   `demo_labels_read == False` at selection time, as the parent runner does.
5. **Order.** `probe` → `collect` → (`select` × 3 arms) → (`evaluate` × 3 arms) → `analyze`.
   Analysis code is written and hashed before the first `evaluate` completes.

## 6. What this control cannot settle

It uses one corruption family (90° target-yaw), one task, one classifier architecture, and one
label budget. A negative result bounds *this* comparator at *this* budget; it does not prove that
no goal-conditioned curator can rank the corruption. A positive result shows the interface was the
binding constraint here, not that endpoint geometry is unnecessary — the certificate still uses
zero labels.
