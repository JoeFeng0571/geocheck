# T-LESS RGB-only deprivileged sensitivity (rebuttal, reviewer mNZR / ey9H)

Frozen: 2026-10-25, before any Pi3 / Depth-Anything output on T-LESS was produced or inspected.

## 0. Tier

Exploratory, reviewer-requested **sensitivity analysis on the frozen T-LESS population**. It is not an
independent confirmation and creates no gate. All endpoints are descriptive. Written after the paper's
frozen T-LESS results (dense rotation .950; SAM2-mask arm .922) were known.

## 1. Population and candidates (unchanged)

The 79 qualified pairs of `results_20260720_tless_external.json` (sha256 `0B304403...`), their frozen
candidate names and model-surface exclusions, the frozen seeds (`stable_seed`), caps (300/600), support
minima (target 200, background 2000), depth range [0.10, 2.00] m, candidate magnitudes (4 cm, 20 deg),
and the frozen readouts (`method_scores`) are reused verbatim. Rotation centers are recomputed by the frozen
line (`center = mean of the predicted reference cloud at cap 600`) on each arm's own cloud.

## 2. Replaced inputs (RGB only)

- **Depth.** Pi3 (`yyfz233/Pi3`, HF weights) on the two RGB frames jointly, input resized (INTER_AREA) to
  518x392; `local_points` bilinearly upsampled to native 720x540. No confidence filtering.
- **Metric scale.** One scalar per pair: `s = median(D / z_pi3)` over frame-0 pixels where both are finite and
  positive, with `D` the Depth-Anything-V2-Metric-Indoor-Large prediction for frame 0 (RGB only).
- **Camera / gauge.** Relative transform cam0->cam1 from Pi3 `camera_poses` (`inv(P1) @ P0`), translation
  multiplied by `s`. Candidate-independent by construction (estimated once per pair from both full frames).
- **Mask.** The frozen SAM2 machinery of the paper's SAM2 arm (commit 2b90b9f, Hiera-L sam2.1 checkpoint,
  sha256 2647878D...), regenerated on this box; per-pair selections are compared to the frozen manifest.

## 3. Arms

| arm | depth | camera | mask | role |
|---|---|---|---|---|
| A | sensor | GT | GT | control: must reproduce frozen rows exactly |
| S | sensor | GT | SAM2 | control: reproduces paper SAM2 arm (.922) |
| E | sensor (Pi3 scaled to sensor median) | Pi3 | GT | isolates pose estimation |
| B | Pi3 x s | GT | GT | isolates predicted depth |
| C | Pi3 x s | Pi3 | GT | depth + pose |
| **D** | Pi3 x s | Pi3 | SAM2 | **fully RGB-only** (headline) |

Arm E uses sensor depth for the clouds and Pi3 relative pose with translation scaled by
`median(sensor z / z_pi3)` on frame 0.

## 4. Endpoints

Per arm, with the frozen scene-cluster bootstrap (10,000 replicates, seed 20260721): dense / covariance /
centroid rotation accuracy, centroid and dense translation accuracy, dense-minus-covariance and
dense-minus-centroid rotation increments with scene directions, coverage and abstention reasons.
Diagnostics: Pi3 relative-pose error against GT (deg, cm), scale `s`, target-region depth AbsRel against
the sensor, background weld residual. Abstention follows the frozen support rules only; the background
residual does not re-qualify pairs.

## 5. Discipline

No parameter above is changed after outputs exist. Any change is logged as a dated amendment and the
original result is reported alongside.
