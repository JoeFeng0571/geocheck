# Preregistration: HB Cross-Dataset Replication of the Frozen T-LESS Boundary

Frozen: 2026-07-20, after T-LESS analysis and before downloading or opening HB.  
Purpose: cross-dataset replication, not a new development opportunity.

HB (HomebrewedDB) is selected by a resource-blind rule: among untouched official BOP19 RGB-D test
archives not used anywhere in GeoCheck and small enough for the remaining confirmation window, use
the smallest nontrivial multi-scene archive after excluding IC-BIN for its two-object narrow scope.
No HB image, pose, mask, depth, or score has been opened.

Official BOP archives and mandatory SHA-256:

```text
hb_base.zip                    15de59e56148d7fa2bc137d1d52900f99e982f29f0b937a5447570749502055e
hb_models.zip                  026a9417387e7225463e63fd0f4ac9b1b15a961d85f3095f9dbf416f0b8bd9b8
hb_test_primesense_bop19.zip   22d0754cd7ea651c0f7ad8d0f244352050fa1329607375dd4ddd7c281d9bbf7a
```

## Frozen transfer

Reuse the T-LESS protocol and camera-gauge amendment without changing:

- all available official scenes are attempted;
- four adjacent image pairs at quantiles `0.20,0.40,0.60,0.80`;
- maximum-minimum visible support target association;
- published camera `world-to-camera` weld, with target excluded from background quality;
- background minimum 2,000 points and 20%-trimmed residual at most `0.02 m`;
- target minimum 200, caps 300/600;
- `+/-4 cm xyz` and `+/-20 degree xy` candidates;
- 1 mm CAD surface equivalence exclusion;
- dense, centroid, covariance, task heuristic, exact quotient refit, and tie tolerance;
- scene-cluster averaging and 10,000 bootstraps at seed `20260720`.

Format-only premise: every selected frame must publish finite `cam_R_w2c` and `cam_t_w2c`. If HB
does not expose a candidate-independent world camera gauge, report `PREMISE_FAILED` and do not replace
HB with another dataset.

## Replication gates

All must hold:

1. at least 10 independent scenes have a qualified pair and rotation comparison;
2. refit 90% interval is inside `[0.45,0.55]`;
3. translation centroid and rotation dense each have mean at least `0.70` and 95% lower bound above
   `0.60`;
4. rotation centroid is exactly/TOST-equivalent to chance;
5. dense-minus-covariance on rotation has a 95% scene-bootstrap lower bound above zero;
6. no leave-one-scene-out dense-minus-covariance mean is negative.

Passing permits the phrase “the dense higher-order rotation increment replicated across two
independent real RGB-D benchmarks.” Failure leaves T-LESS as a single-dataset controlled result and
must be reported. HB remains privileged-mask controlled geometry and is not robot action success.
