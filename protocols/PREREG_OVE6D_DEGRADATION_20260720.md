# Preregistration: OVE6D Optimizer-Strength Degradation and Restricted-Refit Repair

Status: DRAFT — becomes binding (hashed into an execution manifest) after the reproduction
smoke passes and before any dose-response score is computed. Written 2026-07-20, before any
OVE6D inference has run in this environment.

## 1. Question and prospective predictions

The third-party audit (`THIRD_PARTY_DECISION_RULE_AUDIT_20260720.md` §3) classifies OVE6D's
`icpk` selection as class-(a): the selector consumes a rendered-depth outlier fraction
evaluated at each hypothesis's own full-SE(3) ICP optimum, so by the quotient result its
hypothesis margins exist only because the inner optimizer stays local (20 iterations,
correspondence-limited, per-step parameter clamp). This experiment tests that mechanism
prospectively, on the official code, by manipulating only the optimizer's strength.

Predictions, fixed before any score exists:

- **P1 (primary, theorem-level).** The spread of the icpk selection statistic across the 5
  pose hypotheses (per detection: max−min and std of `topk_icp_errors`) **decreases
  monotonically** with ICP strength (dose ordering below), toward the profiled-score
  collapse.
- **P2 (control).** `raw-topk` selection (USE_ICP=False; frozen-gauge pattern) is
  unaffected by the dose axis by construction; its numbers are computed once and serve as
  the anchor.
- **P3 (repair).** Translation-only per-hypothesis ICP (rotation increments zeroed; see
  §4) at the strongest dose retains hypothesis spread at or near the raw-topk level:
  rotation margins are preserved because the correction family no longer contains the
  rotational error directions that separate hypotheses.
- **P4 (system-level, two-sided by design).** Final selected-pose accuracy (ADD(-S) at
  0.1d, official evaluation path) under strengthened ICP may move either way: margins
  collapsing (P1) degrades *selection*, while a stronger optimizer may also pull wrong
  hypotheses into the correct basin, improving the *selected pose*. Both directions are
  reported as observed. The degradation claim is made **only if** accuracy declines; if
  accuracy improves or is flat, the honest conclusion is "selection-signal collapse (P1)
  without system-level harm on this benchmark," and no degradation language enters the
  manuscript.
- **P4b (selection-effect decomposition, declared before any data).** The official
  pipeline outputs both `icp1` (ICP applied to the raw-selected hypothesis; selection
  untouched by ICP) and `icpk` (selection performed on post-ICP evidence) from the same
  hypotheses. Their accuracy difference (icpk − icp1) isolates what post-ICP selection
  *adds* at each dose. Prediction: this selection value-add shrinks toward zero (or below)
  as ICP strength grows, even if absolute accuracy rises through the refinement channel.
  This is the theorem's system-level fingerprint, robust to the P4 basin-capture confound.

## 2. System, data, and environment

- Official OVE6D repository snapshot already audited (read-only clone in
  `third_party_audit/ove6d`, hashes in the audit file); official checkpoints
  (`OVE6D_pose_model.pth`, `lmo_maskrcnn_model.pth`) from the authors' release folder.
- LMO BOP19 test set already on the box (`/root/autodl-tmp/bop/lmo`): 200 images, 8
  objects, official `models_eval`.
- Environment: isolated venv (torch 2.3/cu121, pytorch3d and detectron2 rebuilt from
  source); the authors pinned torch 1.8+cu111, which cannot execute on this GPU
  (Ada, sm\_89), so a modern-stack port is the only runnable configuration. Import and
  headless-EGL rendering smokes passed before this draft.

## 3. Arms and dose axis (config-only where possible)

All knobs except the repair are existing config parameters; no decision-path code changes.

| arm | USE_ICP | ICP_max_iterations | ICP_correspondences | note |
|---|---|---|---|---|
| raw-topk (control) | False | — | — | frozen-gauge pattern |
| icpk weak | True | 5 | 1000 | below official |
| icpk official | True | 20 | 1000 | released configuration |
| icpk strong | True | 80 | 1000 | |
| icpk stronger | True | 320 | 1000 | |
| icpk strongest | True | 320 | 4000 | second axis engaged |
| repair (translation-only) | True | 320 | 4000 | strongest dose, rotation zeroed |

`POSE_NUM_TOPK` stays 5, `VP_NUM_TOPK` stays 50, and every other config value stays at the
released default in every arm.

## 4. The repair patch (explicit, minimal, disclosed)

`estimate_rigid_body_transformation` solves a 6-vector `x` (3 linearized rotations + 3
translations). The repair arm zeroes `x[0:3]` immediately after the solve, before the
transformation is composed. This changes the *correction family* (the theory's prescribed
intervention) and nothing in the selection statistic, rendering, or ranking code. The diff
is ≤3 lines, applied via a runtime flag default-off, and shipped verbatim in the report.
No other source file is modified.

## 5. Endpoints and units

- Per detection (image × object): the 5-hypothesis vector of `topk_icp_errors`; its
  max−min and std (P1/P3); the selected hypothesis index; whether selection changed vs
  raw-topk.
- Per arm: ADD(-S) at 0.1d recall via the official evaluation path (P4), overall and
  per object.
- Cluster unit: **object** (8 clusters) for primary inference (10,000 cluster bootstrap,
  seed 20260720); per-image bootstrap reported as sensitivity. Monotonicity of P1 is
  assessed by the dose-ordering sign pattern of cluster-mean spreads plus a one-sided
  exact test over objects.

## 6. Premise gates (outcome-blind, before any dose arm runs)

1. Codebook construction and the official-configuration pipeline complete on 10 pre-fixed
   smoke images (stride 20 from image list) without error.
2. Official-configuration icpk ADD(-S) on those 10 images is nonzero and the pipeline's
   per-stage outputs are populated (masks, hypotheses, scores). *No numeric reproduction
   tolerance is gated*: the environment port (torch 2.3) makes exact reproduction of the
   paper's numbers a non-goal; the object of study is the within-environment dose
   response, for which the official arm is the internal anchor.
3. If gates fail: report `PREMISE_NOT_MET` with the failing stage; no dose arm runs; the
   audit's class-(a) finding stands unchanged as a source-level result.

## 7. Compute budget and population rule

Projected from smoke timing after gate 1. Default: all 200 images in every arm. If the
projection exceeds 6 GPU-hours total, a pre-fixed stride-2 subsample (100 images, identical
across all arms) replaces it — decided from the timing projection alone, before any dose
score exists.

## 8. Leakage and reporting rules

- No threshold, dose level, or endpoint changes after the first dose-arm score exists.
- All arms run on identical detections/masks (MaskRCNN outputs computed once and cached).
- Negative or inverted P4 is reported with the same prominence as a confirming one.
- Artifacts: per-arm JSON (scores, spreads, selections), the repair diff, config dumps,
  and SHA-256 manifest; everything returned to the local archive before analysis.
