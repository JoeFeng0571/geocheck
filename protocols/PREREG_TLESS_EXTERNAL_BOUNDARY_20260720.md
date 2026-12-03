# Preregistration: Untouched T-LESS Metric-RGBD Boundary Confirmation

Version: 1.0  
Frozen: 2026-07-20, before downloading or inspecting any T-LESS image, depth, mask, pose, or score.  
Dataset status: T-LESS has not been used anywhere in the GeoCheck workspace. YCB-V and LM-O remain
development-only and are excluded.  
Evidence tier: independent real-sensor controlled mechanism confirmation, not robot action success.

Official source: BOP `bop-benchmark/tless`, CC BY 4.0. Use the official BOP19 Primesense test subset,
base metadata, and object models with published SHA-256 values:

```text
tless_test_primesense_bop19.zip  1a18f6bbfb5ac4ced8529f7a35225adfed88c0f62ef38067933e2b541ef1d00b
tless_base.zip                    dd70ca884b7c471a530a952f70c5ab2c212f3d2c2f371be86397442b97d70a7e
tless_models.zip                  6a29c59766b8d2af05e62e71739f0ca7243ad81bc3c7f9a24925504a8cb37928
```

## 1. Population and fixed pair selection

Attempt all 20 official test scenes. For each scene, sort available image IDs and form exactly four
adjacent pairs at lower-index quantiles `0.20,0.40,0.60,0.80`; duplicate pairs are removed. From
objects present in both frames, select the object ID maximizing the minimum visible-mask pixel count
across endpoints, breaking ties by smaller object ID. This uses only support, not any method score.

Each scene is the independent cluster. No failed pair or scene is replaced. T-LESS objects are static;
the executed target motion after camera welding is identity. The experiment therefore tests controlled
task-opposed geometric sensitivity on real RGB-D, not natural action verification.

## 2. Candidate-independent metric weld

Back-project official metric depth with `scene_camera.json`; accept depths in `[0.10,2.00] m`.
Exclude the selected target's visible mask from both endpoint clouds. Other scene geometry is allowed
as static anchor support. Deterministically cap the remaining cloud at 8,000 points, then split it
50/50 by a SHA-256-keyed checkerboard into anchor and held-out support.

Fit one rigid frame-0-to-frame-1 transform by 40-iteration 20%-trimmed point-to-point ICP on anchor
support only, initialized by centroid translation. It must satisfy:

- at least 1,000 anchor and 1,000 held-out points at each endpoint;
- at least 80% finite ICP iterations;
- held-out symmetric 20%-trimmed Chamfer at most `0.02 m`;
- fitted rotation determinant within `1e-3` of one.

The target object never participates in the weld. A failed weld is abstention and remains reported.

## 3. Held-out target and candidates

Back-project the selected target's visible depth mask and require at least 200 points at both
endpoints; deterministically cap each at 600. The frozen reading first applies the background weld to
the endpoint-0 target cloud. Ten wrong candidates then perturb that welded prediction in endpoint-1
camera coordinates:

```text
translation: +/- 4 cm along camera x,y,z                         (6)
rotation:    +/- 20 degrees about x,y through predicted centroid (4)
```

No candidate is substituted. Report BOP symmetry metadata. A rotation candidate whose model-surface
MSSD is below `1 mm` after the official symmetry quotient is excluded as symmetry-equivalent before
any score; its identity and reason remain in the artifact.

## 4. Readings and strong baseline

Lower is better. All deployable readings use identical target points:

- `dense`: symmetric 20%-trimmed Chamfer, no candidate re-fit;
- `centroid`: transported-to-observed centroid distance;
- `covariance`: Frobenius distance between centered covariance matrices;
- `task_heuristic`: centroid for translation and covariance for rotation;
- `candidate_refit`: full-SE(3) optimized residual implemented by exact orbit change of variables,
  so every rigid candidate uses the same candidate-independent optimized set.

Also report directed predicted-to-observed Chamfer and point cap 300. Tie tolerance is
`1e-10 + 1e-6 max(|s_true|,|s_wrong|)`; ties receive half credit.

## 5. Cluster inference and gates

Average correctness over pairs and candidates inside each scene. Use 10,000 scene-cluster bootstrap
replicates with seed `20260720`.

Primary mechanism gate, all required:

1. candidate-refit 90% interval lies inside `[0.45,0.55]`;
2. dense overall accuracy is at least `0.75`, 95% lower bound above `0.65`;
3. centroid translation accuracy is at least `0.75`, 95% lower bound above `0.65`;
4. on rotation, centroid 90% interval lies inside `[0.45,0.55]`, dense accuracy is at least `0.70`
   with 95% lower bound above `0.60`, and dense-minus-centroid 95% lower bound is above zero;
5. all 20 scenes are attempted, at least 15 have a qualified weld, and at least 15 contain a
   qualified rotation comparison.

Eight-point positive-method gate, additional:

6. dense-minus-covariance accuracy on rotation has a 95% scene-bootstrap lower bound above zero,
   and the direction is positive in at least 70% of represented object IDs with at least three scenes.

Items 1--5 permit only external real-RGBD confirmation of quotient collapse and task sufficiency.
Failure of item 6 prohibits dense-superiority language. Passing item 6 supports only a narrow claim
that dense shape retains rotation evidence beyond first and second moments under T-LESS occlusion.

## 6. Required reporting and kill rules

Report every scene/pair, all exclusions, weld residual distribution, coverage, object IDs, cap-300,
directed score, and leave-one-scene-out directions. Ground-truth masks and object identity are
privileged perception and must be disclosed.

- Threshold, pair, object, candidate, or score changes after T-LESS scores invalidate confirmation.
- Fewer than 15 qualified scenes kills external confirmation without replacement.
- Failure of any item 1--5 kills the mechanism headline; failure of item 6 kills the method headline.
- This result cannot rescue the failed six-regime predictor and cannot be called robot-success
  verification.
