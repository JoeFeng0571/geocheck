# Preregistration: ITODD deprivileged real-sensor confirmation

Version: 1.0  
Frozen: 2026-07-19, before downloading or inspecting any ITODD validation image,
depth, pose, mask, object annotation, or method score.

## 1. Independence and evidence tier

A workspace-wide source search found no prior ITODD dataset use. One literature-search
record mentioned `ITODD-MV`; it contained no ITODD data or result. T-LESS, TYO-L,
YCB-V, LM-O, HB, RH20T, RRC2020, and all robot archives used earlier are excluded from
independent confirmation.

Use the public official BOP Hugging Face revision
`55b4e3c777acfa7c0cf9091d0cfc226f06af8cd6` and exactly:

```text
itodd_val.zip
size        195550980 bytes
SHA-256     abeef6b587970d92635cefbc9a0b12601bf2812915b9c74e49c393e39cb9bdd1
```

This is independent real-sensor controlled mechanism confirmation. It is not natural
robot failure detection and cannot replace the Guardian or PlaceYaw results.

## 2. Population, pairs, and target without annotations

Attempt every scene directory in the validation archive. Sort available grayscale image
IDs and form adjacent pairs at lower-index quantiles `0.20, 0.40, 0.60, 0.80`; remove
duplicates. No failed scene or pair is replaced.

Replicate grayscale into three RGB channels. On the first frame, frozen SAM2 automatic
mask generation supplies proposals. Reject proposals touching the image border or with
area outside `[0.02,0.30]` of the image. Select the remaining proposal by decreasing
`predicted_iou`, decreasing `stability_score`, increasing distance of its centroid to the
image center, and increasing proposal index. Frozen SAM2 video propagation transfers
that mask to the second frame. No BOP mask, box, object ID, depth, pose, or camera field
may be read by this stage.

SAM2 is fixed to the official repository commit
`2b90b9f5ceec907a1c18123530e92e794ad901a4`, configuration
`configs/sam2.1/sam2.1_hiera_l.yaml`, and official SAM 2.1 Hiera-L checkpoint:

```text
URL         https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
size        898083611 bytes
SHA-256     2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318
```

The runner rejects a different commit, tracked source modification, configuration, size,
or checkpoint hash before discovering any ITODD scene.

Require at least 400 retained predicted object pixels per endpoint after resizing to the
backbone grid. The selected region is the target; ITODD's static-scene capture contract
defines its executed motion in the reconstructed joint frame as identity.

## 3. Reconstruction and candidate-independent quality gate

Primary backbone: frozen VGGT, the project's predeclared primary. Replication backbone:
frozen Pi3, run and reported separately; no best-of-backbone selection is allowed.

Each pair is reconstructed jointly at `518 x 518`, using only replicated grayscale.
Retain pixels with finite point/confidence and confidence at or above the within-view
median. Detect SIFT correspondences on image regions outside the union of both predicted
masks, ratio-test at `0.75`, and require mutual matches. Split correspondences by a
SHA-256-keyed checkerboard into anchor and held-out sets. Fit an orientation-preserving
3D similarity by 160-iteration RANSAC on anchor points and apply it from frame 0 to frame
1. This weld is candidate-independent.

The pair qualifies only if:

- at least 80 anchor and 80 held-out background correspondences survive;
- RANSAC has at least 40 anchor inliers;
- held-out median 3D residual divided by the robust scene extent is at most `0.03`;
- weld scale is in `[0.5,2.0]`;
- each endpoint retains at least 300 object points after confidence filtering.

The quality-stage JSON schema forbids score, candidate, accuracy, label, GT, pose, depth,
mask-IoU, and success fields. Scoring code runs only after the complete quality artifact
has been written; failed pairs remain abstentions.

## 4. Candidates, readings, and mask stress tests

Deterministically cap each observed target cloud at 600 points. The correct candidate is
the welded frame-0 cloud. Wrong candidates are centered rotations by `+/-20` degrees
about reconstructed x, y, and z axes (six candidates). Translation is omitted because
joint reconstruction has arbitrary scale and the target question is shape information
beyond centroid/moments.

Lower is better. Every method sees identical points:

- `centroid`: Euclidean mean difference;
- `moment234`: sum of separately normalized centered moments of orders 2, 3, and 4;
- `dense`: symmetric 20%-trimmed Chamfer;
- `candidate_refit`: exact full-SE(3) orbit residual, hence candidate invariant;
- `directed`: predicted-to-observed 20%-trimmed Chamfer, diagnostic only.

Tie tolerance is `1e-10 + 1e-6 max(|s_correct|,|s_wrong|)` and ties receive half credit.

Repeat scoring without any selection under five fixed target-mask variants: SAM2 raw
(primary), erosion by 3 pixels, erosion by 7 pixels, dilation by 3 pixels, and dilation
by 7 pixels at `518 x 518`. A variant with fewer than 300 object points abstains and is
retained in coverage. Variants are robustness diagnostics and cannot replace the raw
primary result.

## 5. Cluster inference and binding gates

Average pair/candidate correctness within scene. Use 10,000 scene-cluster bootstrap
replicates with seed `20260721`. Report 95% percentile intervals, leave-one-scene-out
directions, exact one-sided sign tests over nonzero scene directions, all attempted
scenes/pairs, exclusions, quality values, support, and coverage.

Premise gate: at least 10 scene clusters must be attempted and at least 8 must contain a
qualified comparison. Failure stops confirmatory interpretation without changing the
dataset, thresholds, pairs, or masks.

The primary confirmatory status has exactly three values:

- `premise_not_met` if the premise gate fails, reported as insufficient observation-channel
  coverage with no method comparison claim;
- `pass` if the premise, mechanism, strong-baseline, and mask-robustness gates all pass;
- `fail` if the premise is met but any later primary gate fails.

The individual gates and Pi3 replication remain separately reported, so this status cannot
hide which requirement failed.

Mechanism gate, all required on raw SAM2/VGGT:

1. candidate-refit 90% interval lies inside `[0.45,0.55]`;
2. centroid 90% interval lies inside `[0.45,0.55]`;
3. dense accuracy is at least `0.70` with 95% lower bound above `0.60`;
4. dense-minus-centroid 95% lower bound is above zero.

Strong-baseline gate: dense-minus-`moment234` has a 95% scene-bootstrap lower bound
above zero and positive direction in at least 70% of nonzero scene clusters. Failure
prohibits any dense-superiority claim.

Robustness gate: for each of the four erosion/dilation variants, qualified coverage is
at least 70% of raw coverage, dense accuracy is at least `0.60`, and the point estimate
of dense-minus-`moment234` is nonnegative. Failure is reported as mask sensitivity and
cannot be repaired by selecting a different perturbation.

Pi3 replication is successful only if its raw-mask dense-minus-`moment234` point estimate
is positive and its 95% interval includes the VGGT point estimate. Pi3 never substitutes
for a failed VGGT primary.

## 6. Leakage and reporting rules

- The public RGB image bytes and scene/image IDs are the only BOP fields readable before
  scoring. Public depth, camera, pose, GT, masks, boxes, and models are forbidden inputs.
- Public annotations may be opened only after all frozen scores and hashes exist, solely
  to audit whether the automatically selected region overlaps a labeled object. That
  audit cannot filter data or alter any score.
- Backbone, mask, pair, threshold, candidate, metric, or gate changes after any image is
  opened make the run exploratory.
- A negative or underpowered outcome is binding. No reserve dataset is named.
