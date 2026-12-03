# Amendment 2 to `PREREG_OVE6D_DEGRADATION_20260720.md`

Filed 2026-07-20 after the premise-gate smoke run and **before any dose-arm score exists**
(`ove6d_derisk/arms/` empty; only `smoke/smoke_official.json` exists). Reason: the smoke
run exposed a behaviour of the released code that the original endpoint definition did not
specify how to handle. Fixing the rule now, in writing, prevents an after-the-fact choice.

## A2.1 Non-finite hypothesis scores

The released selection statistic is

```
topk_icp_errors = (rendered_depth_outliers).sum(-1) / (rendered_mask).sum(-1)
```

When a post-ICP hypothesis renders an **empty mask**, the denominator is zero and the
entry is `+inf`. Measured in the smoke run (official dose, 10 images, 80 detections):
16/400 hypotheses were `inf`, affecting 6/80 detections; one detection had all five
hypotheses `inf`; the raw (no-ICP) arm had 0/400. Such a hypothesis can never be selected
(`inf` is maximal), so this is a degenerate-pose event, not a scoring bug.

**Rules, fixed now for every arm:**

1. **Spread endpoints (P1/P3) are computed over finite entries only.** A detection with
   fewer than two finite hypotheses contributes no spread value and is counted as an
   abstention.
2. **Non-finite incidence becomes a reported endpoint in its own right** (`inf_fraction`:
   non-finite hypotheses / total hypotheses, and the fraction of detections with any
   non-finite entry), per arm. This is expected to *rise* with ICP strength — a stronger
   optimizer moving hypotheses further, including into degenerate renderings. Rising
   incidence is reported as an observation; it is not counted as evidence for P1.
3. **Accuracy endpoints (P4/P4b) are unaffected**: the selected pose is always a finite
   hypothesis whenever one exists.
4. If any arm's detection-level abstention rate from rule 1 exceeds 25%, the spread
   endpoints for that arm are reported as underpowered and are not used for the
   monotonicity assessment.

## A2.2 Timing-based population decision (procedure unchanged, values recorded)

Per §7 of the preregistration, the population is decided from a timing projection made
before any dose score exists. Recorded measurements: the official-dose smoke run processed
10 images / 80 detections in 90.8 s. The projection and the resulting choice (`all` 200
images vs. the pre-fixed stride-2 subsample of 100) are logged in the execution manifest
before the arm sequence starts.

## A2.3 Environment-port patches (disclosure, no endpoint change)

Running the 2022 codebase on this GPU requires torch ≥ 2.x, and four mechanical
incompatibilities were fixed; each is semantics-preserving and disclosed in the report:

| # | file | change | why it cannot alter results |
|---|---|---|---|
| 1 | `lib/geometry.py` | `selem=` → `footprint=` | scikit-image keyword rename, same operator |
| 4 | `evaluation/utils.py` | codebook gather index moved to CPU | torch ≥1.13 forbids CPU-tensor[CUDA-index]; same gather, same order |
| 5 | `evaluation/pplane_ICP.py` | `np.real(...)` on `np.linalg.eig` output | numpy 2 returns complex dtype for symmetric input; imaginary part verified **exactly 0.0** on this box |
| 6 | `evaluation/utils.py` | selection argmax moved to CPU | same rule as #4; a CPU index is legal against CPU and CUDA tensors alike |

Patch 2 (recording the hypothesis-score vectors and selected indices into the return dict)
is observation-only. Patch 3 is the preregistered repair family, active only in the repair
arm. No decision, scoring, or ranking line is modified by any of these.
