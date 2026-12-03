# Amendment 1 to the T-LESS SAM2 Sensitivity Protocol (v1.1 -> v1.2)

Date: 2026-07-20. Written **before any SAM2 output exists for T-LESS** (pre-check not yet
run; verifiable from the absence of any T-LESS SAM2 artifact on the box). Thresholds and
endpoints are untouched; this amendment corrects factual descriptions of the frozen pipeline
that were wrong in v1.1 §2/§3.0, discovered by reading the frozen runner source before
building the sensitivity runner.

## A1. The frozen T-LESS pipeline is sensor-depth backprojection, not VGGT

v1.1 §2 described the unchanged pipeline as "VGGT backbone, 518x518, confidence filtering".
That description belongs to the ITODD RGB-only machinery. The actual frozen T-LESS runner
(`code_release/run_tless_boundary.py`, hash in `TLESS_EXTERNAL_CODE_FREEZE_20260720.md`)
backprojects **sensor depth** at native resolution under the target mask (GT `mask_visib`),
600/300-point caps, pose-based camera weld; no learned reconstruction is involved.

Corrected single-variable statement: the only changed input is the **target mask source** —
GT `mask_visib` is replaced by the SAM2 automatic region (generated on frame-0 RGB,
propagated to frame-1), evaluated at native image resolution. Depth (sensor-tier), the
pose-based weld (calibration-tier), all point caps, seeds, candidate magnitudes, scoring
functions, and the bootstrap remain byte-identical code paths.

## A2. Pre-check IoU grid: native resolution, not 518

v1.1 §3.0 said "max-IoU at the 518 grid". Corrected: max-IoU is computed at the **native
mask resolution** (the resolution of `mask_visib` and the depth map), because that is where
the mask enters the frozen backprojection. Thresholds unchanged: median max-IoU >= 0.25
across the 12 pre-check pairs AND >= 8/12 propagation survival (frame-1 region >= 2,000 px).
A pair whose generation stage yields no qualifying proposal counts as IoU 0.0 and
non-surviving (conservative, reported in full under E0).

## A3. Candidate construction in the SAM2 arm

- Rotation candidates pass through the same code path (`candidate_deltas(center)`); `center`
  is the centroid of the (weld-transported) target cloud, which in the SAM2 arm is the
  SAM2-region cloud centroid. This is the v1.1 "predicted region centroid" wording made
  precise.
- The frozen run excluded rotation candidates that are model-surface symmetry-equivalent
  (<1 mm MSSD), which requires GT object identity and pose. The SAM2 arm **reuses the
  frozen per-pair exclusion decisions verbatim** from the frozen artifact
  (`results_20260720_tless_external.json`, `excluded_candidates`), so the candidate set is
  identical across arms and no new GT field is read at SAM2 scoring time.
- The frozen run's target-object association (`associate_target`) used GT; the SAM2 arm has
  no object identity by construction. Whether the SAM2 region coincides with the frozen
  target object is exactly what the post-score region-identity audit (v1.1 §4 control 2)
  measures; the pre-check gate additionally screens gross region failure before the full run.

## A4. Self-containment of the pre-check runner

The pre-check runner copies `select_automatic_proposal` (from
`itodd_deprivileged_core.py`) and the SAM2 loader/propagation functions (from
`run_itodd_deprivileged.py`) **verbatim** rather than importing them, to avoid dragging the
ITODD import chain onto the T-LESS box path. Both source files' SHA-256 are recorded in the
execution manifest next to the runner hash; the copies carry provenance comments. Frozen
SAM2 identity checks (commit 2b90b9f, config, checkpoint bytes + SHA-256) are retained
verbatim.

## A5. Abstention thresholds are the frozen runner's own support rules

v1.1 §3 pre-stated "<300 SAM2-masked object points after confidence filtering" — again an
ITODD-machinery description. Corrected to the frozen T-LESS runner's own rules, unchanged in
code: target raw support < 200 valid-depth points under the mask at either endpoint
(`TARGET_MIN_POINTS`), background support < 2,000 (`BACKGROUND_MIN_POINTS`), plus SAM2
generation/propagation failure. Background weld-residual is computed and reported as a
diagnostic in the SAM2 arm but does not re-qualify the frozen 79-pair population. Recorded
before any SAM2 **score** exists (mask npz files exist at amendment time; scores do not),
in compliance with leakage rule §6.

## A6. No other change

Endpoints E0-E4, abstention rules, controls (same-session GT byte-replication before the
SAM2 arm; post-score overlap audit; erosion/dilation diagnostics), leakage rules, and the
privilege-tier rebuttal boundary are unchanged from v1.1.
