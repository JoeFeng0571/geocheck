# Preregistration: Does AlignPose's post-refinement selector collapse?

Written 2026-07-25, before any AlignPose score on target data existed.
Frozen prior to running `gen_templates` on the target object set.

## 0. Provenance of the question

Source-level audit (this repo, supplement §"Third-Party Decision-Rule Audit") established that
AlignPose's scene routine calls one duplicate-suppression function twice around its refiner, on a
single `score` column whose meaning changes in between:

- `src/utils_multiview/pipeline/refinement_pipeline.py:216-222` — NMS #1 ranks by **detector
  confidence** (safe, class b).
- `:103` `mean_cost = torch.mean(final_costs)`; `:182` `return refined_pose_wm, 1 - cost.item(),
  failed`; `:234` writes that value over the `score` column.
- `:239-249` — NMS #2 ranks by the **overwritten** column;
  `src/utils_multiview/nms/nms_3d_base.py:54-61` sorts descending, `:106-108` keeps the maximum,
  `:96-115` suppresses every candidate whose 3D IoU exceeds the threshold.
- `nms: true` is the default (`opts.py`) and is set explicitly in every released config, in the
  default `inter-object` mode.

Conditions (i)–(iii) of Proposition 1 therefore hold for the second selection step. Unlike OVE6D,
no functional mismatch separates the optimized objective from the reported statistic. **Whether the
ranking actually collapses is what this experiment measures.** Repository pinned at commit
`acbd76da8d4845d197769b8b92e91c6b18785541`.

## 1. Quantity under test

For candidate pose `T`, AlignPose's selector consumes

    s(T) = 1 - mean over views of L_FEC( refine_SE3(T) )

where `refine_SE3` is the pixloc `ClassicOptimizer` (Levenberg-Marquardt over SE(3), 30 iterations
in the released configs) minimizing exactly `L_FEC`.

## 2. Arms

`run_mv_refinement` already records `initial_loss` and `final_loss` per view
(`refinement_pipeline.py:105-109`), so the first two arms come from **one** run and share features,
crops and cameras exactly.

| Arm | Statistic | Prediction |
|---|---|---|
| **pre-refine** | `1 - mean(initial_costs)` — same functional, at the *unoptimized* candidate | separates |
| **post-refine** (primary) | `1 - mean(final_costs)` — the released selector's scalar | collapses |
| **ladder** | post-refine at `num_iters` ∈ {5, 30, 120, 300} | collapse deepens with iterations |
| **restricted** (secondary) | rotation frozen, translation free | separation restored |

The pre-refine arm is the control that makes the result interpretable: without it, a low
post-refine accuracy is indistinguishable from "the feature-metric loss never had the signal."

The ladder is the discriminating comparison against our OVE6D result. OVE6D's margins were flat
under a 16× stronger inner optimizer because it *reports a different functional than it optimizes*.
AlignPose reports the functional it optimizes, so the same dose ladder must behave **differently**
here. A flat ladder here would count against our account, not for it.

## 3. Candidates: a perturbation ladder, not a single coarse offset

Proposition 1 concerns exact profiling. A finite-iteration local LM only realizes it when competing
candidates fall in a shared basin. Testing only the coarse ±4 cm / ±20° offsets used in the
T-LESS/TYO-L protocol would therefore design the experiment to fail. Candidates are generated from
each GT pose `T_gt` at three magnitudes per mode, frozen here:

- rotation: ±5°, ±10°, ±20° about camera x and y through the object centroid
- translation: ±0.5 cm, ±2 cm, ±4 cm along camera x, y, z

Each (reference = `T_gt`, opposed = perturbed) forms one paired comparison. **The predicted signature
is a gradient: collapse strongest at the smallest perturbation and weakening as candidates separate
into distinct basins.** A uniform result at every magnitude is evidence against the basin account.

## 4. Endpoints and decision rule

Primary endpoint: tie-aware ranking accuracy — the pair scores 1 if the reference attains the
higher `s`, 0 if the opposed does, and 0.5 on a tie, with ties declared at `|Δs| < 1e-6` (frozen
here, before any score is seen).

Primary test: paired difference `acc(pre-refine) − acc(post-refine)`, bootstrapped over
**object-level clusters** (10,000 replicates, seed 20260725), reported per perturbation magnitude.

- **GREEN — collapse confirmed**: the 95% CI lower bound of the paired difference exceeds 0 at the
  smallest rotation magnitude, and post-refine accuracy is not distinguishable from .500 there.
- **AMBER — partial**: the difference is significant but post-refine stays clearly above .500.
- **RED — no collapse**: the CI covers 0. Reported as such. The manuscript then retains the
  source-level condition finding and adds this as a second negative result, exactly as the OVE6D
  ladder was reported after falsifying its own prediction.

No outcome selects the analysis. All three verdicts are publishable and their manuscript
consequences are written above before the first score exists.

## 5. Premise gate (checked before any target score)

1. Environment: torch CUDA + EGL offscreen rendering gates pass (both passed 2026-07-25 21:0x).
2. Refinement converges: `final_cost < initial_cost` for a majority of candidates. If refinement
   does not reduce its own objective, the run is misconfigured, not informative.
3. **Signal exists**: pre-refine ranking accuracy must exceed .500 with a bootstrap CI excluding it.
   If the feature-metric loss cannot separate a ±20° error even before optimization, the experiment
   cannot speak to collapse → `premise_not_met`, stop, report as a stopped gate.

A stopped premise gate is not method evidence and no reserve dataset replaces it.

## 6. Exclusions, declared in advance

- Candidates with `failed=True` (optimizer divergence, `refinement_pipeline.py:172-174` returns the
  initial pose) are tabulated separately and excluded from the primary endpoint. Their count is
  reported. They cannot be silently kept: a failed refine returns the *initial* pose, which would
  masquerade as the pre-refine arm.
- Objects with fewer than 2 usable multi-view clusters are excluded before scoring.

## 7. Scope

T-LESS, BOP19 Primesense, multi-view clusters as defined by the repository's own
`data/bop_test_targets/tless/test_targets_multiview_bop25.json`. Five objects for the smoke run;
extended to 15 if the premise gate passes and time allows. Object-level clustering throughout.

This measures **one released system's selection path**. It does not evaluate AlignPose's pose
accuracy, and no claim is made about the accuracy that paper reports. The failure mode under test is
a composition property, not an implementation error.

## 8. Reporting rule

Two-sided: the outcome is reported whichever way it falls, with the same prominence, in the same
section. Raw per-candidate scores and the analysis script are archived with SHA-256 before any
number enters the manuscript.
