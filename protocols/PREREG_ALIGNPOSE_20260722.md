# AlignPose Released-Confidence Audit

Date: 2026-07-22, written and frozen **before any AlignPose output score is computed or viewed**.
Status: **exploratory audit of a third-party released system.** Not confirmatory evidence for the
readout hierarchy; it tests one clause of Proposition 1 on code we did not write.

## Claim under test

AlignPose (Mikeštíková et al., CVPR 2026) selects safely — duplicates are suppressed by *detector*
confidence before any refinement — but the confidence it *releases* is
`s = 1 - mean(L_FEC)` evaluated at the refined pose: a monotone function of the multi-view
feature-metric objective it has just minimized, offered "in practical scenarios such as object
grasping."

Proposition 1's condition (ii) — the reported evidence *is* the optimized residual — therefore
holds for that scalar. Condition (i) holds to the extent that the SE(3) refinement can reach the
candidate error. The prediction is that this scalar cannot rank candidate poses.

## The comparison that decides it

Both scores exist on the *same* hypotheses, so no new machinery is needed:

- **independent evidence**: the input detector confidence in
  `data/inputs/tless/co-op-f3dt2d-5-hypo_tless-test_*.csv`, computed before any refit;
- **profiled evidence**: AlignPose's released confidence in the refinement output.

Ground truth is T-LESS BOP19 `scene_gt.json`, already on the machine.

## Primary endpoint

For every hypothesis that both scores cover, label it correct if the refined pose is within the BOP
MSSD threshold of ground truth, incorrect otherwise. Report

- `AUROC_profiled` — released confidence separating correct from incorrect;
- `AUROC_independent` — input detector confidence on the same hypotheses;
- their paired difference, with a detection-cluster bootstrap (10,000 replicates, seed 20260722).

Secondary: per-detection top-1 selection accuracy under each score.

## Predictions

- P1 `AUROC_profiled` is not above chance: its 95% interval contains 0.5.
- P2 `AUROC_profiled <= AUROC_independent`.

## Reporting rules — both outcomes fixed in advance

- **Outcome A — prediction holds.** Report as the audit's first confirmed hit on released code,
  beside OVE6D (which the same audit cleared). State the effect size, not just the direction.
- **Outcome B — the released confidence ranks well.** Report it in the main text as a failed
  prediction, with the same prominence Outcome A would get. The honest reading would be that
  condition (ii) holding is not sufficient here, most likely because the local refinement does not
  reach the candidate error — the optimizer-locality account, which our OVE6D ladder falsified for
  *that* system and which would then be operative for this one. It is **not** permitted to run this
  and report only a favourable result.
- **Outcome C — insufficient coverage.** If fewer than 200 hypotheses across at least 5 scenes
  produce both scores, report `INCONCLUSIVE` with the coverage figure and make no claim.

## Prohibited

- Changing the hypothesis set, the input CSV, or the scenes after seeing any score.
- Tuning any AlignPose hyperparameter, template or representation setting to move the endpoint.
- Reporting the paired difference without the coverage and the failure count.

## Environment disclosure

The released environment specifies torch 2.8+cu126; the `pycocotools` build in the shipped YAML
fails because Cython is ordered after it, and the pip cache must be redirected off the 30 GB system
disk. Both are recorded here as porting fixes, not method changes. Any further patch required to
execute the code will be listed with the line it touches, as was done for OVE6D.

---

## Withdrawn before execution — 2026-07-22

Stopped after environment setup and template generation (19/30 objects), **before the refinement
stage produced any AlignPose confidence**. No output score was computed, viewed, or analysed, so
there is no outcome to report and nothing is being withheld.

Reason: the expected value was judged negative. AlignPose refines each hypothesis with a *local*
feature-metric optimiser initialised at that hypothesis. Condition (ii) holds — the released
confidence is the minimised objective — but condition (i) requires the fitted nuisance orbit to
contain the candidate error, which for a local optimiser holds only within a single basin. The
supplied hypotheses differ by large rotations and would in general converge to different optima
with different residuals, so the most likely result was Outcome B: the confidence ranks, the
predicted collapse does not occur. Under this protocol Outcome B must be reported in the main text
at the same prominence as Outcome A, which would place a *second* unfulfilled collapse prediction
beside OVE6D at a cost of main-text space.

This protocol is **not** shipped with the code supplement: the paper makes no AlignPose
experimental claim, and shipping a protocol with no executed outcome would invite a question the
paper has no result to answer. It is retained here as a local record of a decision taken before
any data existed.
