# Preregistration: TYO-L External Moment-Hierarchy Replication

Version: 1.0  
Frozen: 2026-07-20, before downloading or inspecting any TYO-L archive, image, depth,
mask, pose, metadata, or method score.  
Dataset status: a workspace-wide text search found no prior TYO-L/`tyol` use. T-LESS,
HB, YCB-V, LM-O, and RH20T are excluded from independent confirmation.  
Evidence tier: independent real-RGBD controlled action-candidate ranking. It is not a
robot-success experiment.

Official source: BOP `bop-benchmark/tyol`, CC BY-NC 4.0. Use only the official BOP19
test subset, base metadata, and object models. Record archive SHA-256 values before
extraction; any download whose final URL is not under the official BOP HuggingFace
repository is invalid.

## 1. Premises and population

Attempt every scene listed in `test_targets_bop19.json`. No failed scene or pair is
replaced. A valid experiment requires at least 15 attempted scenes and 15 qualified
scene clusters. The following are outcome-blind premise checks:

1. RGB-D frames, visible masks, intrinsics, depth scale, and public object poses exist.
2. Each scene contains a target object in at least two frames.
3. The camera is fixed within a scene. If camera world poses are published they define
   the candidate-independent weld. Otherwise identity is used only when held-out
   non-target background has symmetric 20%-trimmed Chamfer at most `0.02 m`.
4. At least 15 scenes retain a qualified target comparison.

Failure of a premise stops the experiment before target scores. No alternate dataset,
split, threshold, or cluster definition may replace it under this preregistration.

## 2. Fixed pair and target selection

Sort image IDs within each official scene and form four adjacent pairs at lower-index
quantiles `0.20, 0.40, 0.60, 0.80`; remove duplicate pairs. For each pair, among object
instances present at both endpoints choose the object ID maximizing the minimum visible
pixel count, breaking ties by smaller object ID and then smaller ground-truth index.

When duplicate instances share an ID, associate endpoints by the smallest model-frame
translation under public poses. Object poses are used only to identify the executed
rigid action and associate the target, analogous to a known robot command. They never
enter a score or select a candidate after scoring.

## 3. Gauge, observation, and candidates

Back-project metric depth in `[0.10, 2.00] m`. Exclude the selected target visible mask
from background. Deterministically cap background at 8,000 points and target at 600
points; require 2,000 background and 200 target raw points per endpoint.

Let `G_0,G_1` be public model-to-camera target poses and `W` the fixed camera weld.
The declared executed target action in endpoint-1 coordinates is

```text
A = G_1 G_0^{-1} W^{-1},       P_ref = A W P_0 = G_1 G_0^{-1} P_0.
```

This use of public pose specifies the candidate action; the observed endpoint cloud
`P_1` remains held out. Ten wrong candidates perturb `P_ref` in endpoint-1 coordinates:

```text
translation: +/- 4 cm along camera x,y,z                         (6)
rotation:    +/- 20 degrees about x,y through P_ref centroid     (4)
```

The candidate list is complete. Official model symmetry metadata is reported. A
rotation candidate with model-surface MSSD below 1 mm is excluded before scoring.

## 4. Frozen readings

All scores use exactly the same 600 target points and no candidate-dependent fit.
Lower is better.

- `centroid`: Euclidean mean difference;
- `covariance`: Frobenius difference of centered second moments;
- `moment3`: Frobenius difference of centered third-moment tensors, normalized by the
  observed tensor Frobenius norm plus `1e-12`;
- `moment4`: Frobenius difference of centered fourth-moment tensors, normalized in the
  same way;
- `moment234`: sum of independently normalized second-, third-, and fourth-moment
  Frobenius differences;
- `dense`: symmetric 20%-trimmed Chamfer;
- `directed`: predicted-to-observed 20%-trimmed Chamfer;
- `candidate_refit`: exact full-SE(3) orbit residual, identical for all rigid candidates.

For translation, the declared strong task heuristic is centroid. For rotation, it is
`moment234`, which strictly contains the second-moment reading used in T-LESS. No weight,
normalization, or method selection is fitted on TYO-L. Tie tolerance is
`1e-10 + 1e-6 max(|s_ref|,|s_wrong|)`; ties receive half credit.

## 5. Inference and gates

Average candidate correctness over pairs inside each scene. Each scene is one cluster.
Use 10,000 scene-cluster bootstrap replicates with seed `20260720`. Report 95% percentile
intervals, leave-one-scene-out directions, and exact one-sided sign tests over nonzero
scene directions.

All mechanism gates are required:

1. candidate-refit 90% interval lies inside `[0.45,0.55]`;
2. translation centroid accuracy is at least `0.75` with 95% lower bound above `0.65`;
3. rotation centroid 90% interval lies inside `[0.45,0.55]`;
4. rotation dense accuracy is at least `0.70` with 95% lower bound above `0.60`;
5. dense-minus-centroid rotation 95% lower bound is above zero;
6. all official scenes are attempted and at least 15 qualify.

Replication gate:

7. dense-minus-covariance rotation has a 95% lower bound above zero and at least 70%
   positive direction among nonzero scene clusters.

Strong-baseline gate:

8. dense-minus-`moment234` rotation has a 95% lower bound above zero and at least 70%
   positive direction among nonzero scene clusters.

Passing 1--7 permits cross-dataset replication only beyond first and second moments.
Dense-superiority language requires item 8 as well and remains limited to these frozen
finite-moment baselines. Failure of 7 or 8 is reported and narrows the claim; it cannot
be repaired by selecting `moment3` or `moment4` post hoc.

## 6. Leakage and reporting rules

Report all attempted scenes, every pair and exclusion, raw support, background residual,
coverage, object IDs, all candidate directions, and all declared readings. Public masks,
poses, identity, and fixed camera are privileged and must be disclosed.

Archive download and premise inspection may occur only after this file, runner, analyzer,
and tests are hashed. Target score output may be opened only after archive hashes and all
premise counts are recorded. Any parameter or code change after target scores makes the
run exploratory and prohibits confirmation language.
