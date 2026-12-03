# Sensitivity Protocol: T-LESS Mask-Deprivileged Decay Measurement

Version: 1.1 (draft awaiting user approval; no execution before approval)
Drafted: 2026-07-20, after the ITODD premise stop and Demo-SCORE completion.
v1.1 (same day): added the Section 3.0 viability pre-check gate with pre-fixed threshold and
the Section 8 privilege-tier rebuttal boundary, following external review. Factual basis for
the pre-check: ITODD's SAM2 stage itself completed 4/4 with 7/8 propagations surviving, but
whether automatically selected regions coincide with objects was never audited (no scores
were ever emitted, and the overlap audit was score-gated). Evidence about SAM2 region
identity on textureless industrial imagery is therefore zero in both directions, which is
exactly the condition under which a cheap pre-check must precede a full run.

## 0. Tier and framing (binding)

T-LESS target outcomes were opened on 2026-07-20 (frozen run). Under
`LOCAL_STAGE_ROUND3_FREEZE_20260721.md`, everything here is a **sensitivity analysis**,
never a new independent confirmation. Its manuscript role: replace the unanswered reviewer
question "how much of the increment survives without GT masks?" with a measured decay
number. No gate, threshold, or pass/fail status is created; endpoints are descriptive.

## 1. Question

On the frozen T-LESS population, how do dense rotation accuracy and the
dense-minus-covariance rotation increment change when the GT visible mask is replaced by
SAM2 automatic region selection, **all else byte-identical**?

Frozen reference values (GT masks): dense rotation .950 [.919,.978];
dense−covariance +.0875 [+.059,+.119].

## 2. Single-variable design

Unchanged from the frozen T-LESS run (same code paths, same hashes):
- 20 scenes, the identical 79 qualified pairs and their pose-based candidate-independent
  welds (masks never entered the weld);
- VGGT backbone, 518×518, confidence filtering, 600-point cap;
- candidates: ±4 cm translations (camera x,y,z), ±20° rotations (camera x,y) through the
  predicted region centroid; static-scene contract defines the reference action as identity;
- readings: centroid, covariance, symmetric 20%-trimmed Chamfer (dense), directed
  (diagnostic); frozen tie tolerance; 10,000 scene-cluster bootstrap, seed 20260721.

Changed (the only variable):
- target region from SAM2 automatic mask generation on frame 0, propagated to frame 1 —
  using the ITODD-frozen SAM2 machinery verbatim: commit `2b90b9f`, Hiera-L checkpoint
  (hash-checked), same proposal filters (border exclusion, area in [0.02,0.30]) and the
  same deterministic selection rule (predicted_iou, stability_score, centroid distance,
  index). No BOP mask, box, object ID, depth, pose beyond the already-used public camera
  weld is read at scoring time.

## 3.0 Viability pre-check gate (pre-fixed; runs before the full pipeline)

Before any full-run stage, run only SAM2 generation + propagation on the frozen pairs of
three pre-fixed scenes --- **scenes 1, 10, and 20** (chosen now, deterministically spread
across the ID range; not adjustable) --- and compute, per pair:

- max-IoU at the 518 grid between the SAM2 region and any annotated object instance
  (GT masks are already-consumed inputs of the frozen run; no target score exists or is
  produced at this stage);
- propagation survival: frame-1 region present with at least 2,000 pixels.

Go / no-go criterion, fixed now and not revisited after seeing results: proceed to the full
run iff **median max-IoU >= 0.25 across the pre-check pairs AND at least 8 of the 12 pairs
survive propagation**. Otherwise stop and report: "automatic segmentation cannot reliably
select target regions on this texture regime (pre-check IoU distribution reported in full);
mask deprivileging is observation-channel-limited on textureless industrial data" --- an
honest boundary parallel to ITODD, at minutes of GPU cost.

Rules: the pre-check may not tune the selection rule, filters, or any downstream parameter;
its scenes remain in the full run unchanged if the gate passes; its full IoU distribution is
reported in either branch (endpoint E0). The IoU threshold is deliberately permissive
(0.25): part-level masks are legitimate "deprivileged mask quality" data --- the gate only
screens out selecting the wrong surface entirely (table or background), which would make the
full run measure region identity rather than mask degradation.

## 3. Abstention and coverage (pre-stated)

- A pair abstains if either endpoint retains <300 SAM2-masked object points after
  confidence filtering, or SAM2 propagation loses the region. Abstentions are retained in
  coverage reporting, never replaced.
- Report: qualified-pair coverage vs the frozen run's 79, per-scene coverage, and scene
  count with ≥1 qualified pair. If <10 scenes retain a qualified pair, report the decay
  measurement as underpowered; do not re-tune the selection rule.

## 4. Controls and confounds (pre-stated)

1. **Same-session GT replication:** rerun the frozen GT-mask pipeline on the same machine
   first; its raw JSON must be byte-identical to the frozen artifact before the SAM2 arm
   runs (guards environment drift).
2. **Region-identity audit (post-scores):** after all SAM2 scores are written, open GT
   masks solely to report the overlap distribution between the SAM2 region and annotated
   objects (IoU per pair; fraction of pairs whose region is background/table). This audit
   cannot filter pairs or alter scores.
3. **Known confound:** SAM2 may select near-planar background regions, for which centered
   rotation is partially self-similar and dense may legitimately tie; the overlap audit
   quantifies this channel. It is part of the honest answer, not a nuisance to exclude.
4. **Mask-boundary robustness:** repeat scoring under erosion/dilation ±3 px (diagnostic
   only, mirroring the ITODD-frozen variants).

## 5. Endpoints (descriptive, pre-stated sentence templates)

- E1: SAM2-arm dense rotation accuracy with 95% scene-bootstrap CI.
- E2: SAM2-arm dense−covariance rotation Δ with CI and scene directions.
- E3: coverage (pairs, scenes) and abstention reasons.
- E4: overlap-audit distribution.

Paper sentences (filled with whatever comes out): "Replacing GT visible masks with frozen
SAM2 automatic selection retains coverage of X/79 pairs; dense rotation accuracy moves from
.950 to A [CI], and the covariance increment from +.0875 to B [CI]. The automatically
selected region overlaps an annotated object in Z% of pairs." A negative or collapsed B is
reported identically.

## 6. Leakage rules

- No selection-rule, threshold, filter, or candidate change after any SAM2 score exists.
- GT masks are opened only in the post-score audit (control 2).
- The frozen T-LESS artifacts are never modified; the SAM2 arm writes new files only.

## 7. Compute plan (for approval)

SAM2 mask generation + propagation on 79 pairs, VGGT re-inference on qualified pairs,
scoring, bootstrap: estimated 2–4 h on the existing 4090 box. Code: a new runner reusing
`run_tless_boundary.py` scoring internals and `itodd_deprivileged_core.py` SAM2 machinery;
runner + tests hashed into an execution manifest before GPU use.

## 8. Scope boundary for the rebuttal (pre-written)

Even a fully surviving decay measurement removes only the mask privilege; metric depth and
the pose-based weld remain. The prepared position distinguishes privilege tiers:

- **Annotation-tier** (GT visible mask): the only input hand-labeled by humans and
  unavailable at deployment. This protocol measures exactly its cost.
- **Calibration-tier** (camera pose, used only for the weld): rig metadata, obtainable in
  deployment via calibration or SLAM; the paper's own PlaceAtYaw pipeline already
  demonstrates the SIFT background-weld alternative that needs no pose.
- **Sensor-tier** (metric depth): a native output of the RGB-D sensor, not an annotation;
  removing it changes the reconstruction problem, not the verification question.

The honest sentence: "the sensitivity analysis removes the annotation-tier privilege
entirely; the remaining inputs are calibration- and sensor-tier, available in deployment by
construction." No claim that all privileges were removed is permitted.

## Self-review record (设计自审)

- 判据: descriptive endpoints only, sentence templates pre-stated — no post-hoc claim shaping. ✓
- CI: frozen scene-cluster bootstrap machinery, new documented seed. ✓
- 控制项: same-session GT byte-replication; post-score overlap audit; erosion/dilation. ✓
- 混淆项: non-object region selection and planar self-similarity named in advance and
  quantified by the audit rather than excluded. ✓
- 平局: frozen tie tolerance inherited. ✓
- 泄漏: GT only post-scores; no tuning after first score. ✓
- v1.1 追加: 预检阈值(median IoU>=0.25, 8/12 propagation)在看到任何预检结果前定死；
  预检不得调参、场景预先固定为 {1,10,20}、两分支都全量报告 IoU 分布。 ✓
- v1.1 追加: 特权三层(标注/标定/传感器)rebuttal 边界预写，禁止"全部去特权"措辞。 ✓
