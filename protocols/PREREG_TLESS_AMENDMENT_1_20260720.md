# T-LESS Protocol Amendment 1: Use Published Camera Gauge

Date: 2026-07-20  
Timing: after archive SHA verification and BOP-format inspection, before any target cloud was scored.

The frozen BOP19 files expose official per-frame `cam_R_w2c` and `cam_t_w2c` in
`scene_camera.json`. The original protocol conservatively assumed these were unavailable and proposed
estimating the inter-frame gauge by background ICP. That estimator is unnecessary and would add an
avoidable nuisance error.

The frame-0-to-frame-1 weld is therefore fixed exactly as

```text
T_weld = T_world_to_camera_1 inverse(T_world_to_camera_0).
```

Camera translations and depth are converted from millimetres using the published per-frame
`depth_scale`. Target object pose is not used in this transform. Background geometry outside the
selected target's visible mask remains a candidate-independent held-out quality check: require at
least 2,000 points per endpoint and symmetric 20%-trimmed Chamfer after the official weld at most
`0.02 m`. The anchor/ICP-count and determinant clauses are removed; the published rotations are
instead validated for orthonormality and determinant within `1e-3` of one.

If an object ID has multiple instances, instances are linked across frames by minimum world-frame
translation among equal object IDs, using BOP GT pose only for identity association. Selection still
maximizes the minimum visible-mask support and breaks ties deterministically. Associated GT object
pose never enters the weld or any deployable score.

All pair quantiles, support thresholds, target caps, candidates, readings, baselines, cluster unit,
statistical gates, and kill rules remain unchanged. This amendment improves gauge fidelity but does
not broaden the claim beyond controlled real RGB-D mechanism confirmation.
