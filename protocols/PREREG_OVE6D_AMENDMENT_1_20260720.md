# Amendment 1 to `PREREG_OVE6D_DEGRADATION_20260720.md`

Filed 2026-07-20, **before any dose-arm score exists** (verifiable: the box's
`ove6d_derisk/arms/` directory is empty; only codebooks and patched sources exist).
Reason: infrastructure, not results — no outcome has been observed for any arm.

## A1. Detection front end: GT masks primary, MaskRCNN confirmatory

The released `lmo_maskrcnn_model.pth` is distributed only through a Google Drive folder
that this environment can reach at 15–30 kB/s with repeated mid-transfer termination
(three interrupted attempts logged). Rather than let front-end download bandwidth gate the
experiment, the population is amended as follows:

- **Primary arms** use BOP `mask_visib` ground-truth masks as the detection front end, one
  instance per annotated object per image. All other stages are the official code path:
  the same `utils.OVE6D_rcnn_full_pose` call, the same viewpoint codebooks, the same
  per-hypothesis ICP, and the same rendered-depth outlier selection statistic.
- **Confirmatory arms** (run only if the checkpoint completes) repeat `raw_topk`,
  `icpk_official`, and `icpk_strongest` with the official MaskRCNN front end, to check
  that the dose ordering is unchanged by detection source.

**Why this is scientifically acceptable, stated plainly.** The object of study is the
*selection* stage: whether the spread of the per-hypothesis selection statistic collapses
as the inner ICP is strengthened (P1), and whether restricting the correction family
restores it (P3). The mask source enters upstream of that stage and is identical across
all arms within an experiment. Replacing a learned detector by GT masks *removes*
detection noise as a confound and makes the dose comparison cleaner, at the cost of no
longer being an end-to-end reproduction of the published system.

**What this costs, stated equally plainly.** With GT masks the result is a mechanism
finding on the released decision rule, **not** a statement about the published
end-to-end numbers. No claim of the form "OVE6D's reported accuracy degrades" may be made
from the primary arms alone; permitted phrasing is "the released selection rule's
hypothesis margins collapse as its inner optimizer is strengthened, measured on LM-O with
detection held fixed." Manuscript text must carry the GT-mask disclosure wherever the
result appears, alongside the existing privilege table.

## A2. Endpoint and prediction changes: none

P1, P2, P3, P4, P4b, the dose ladder, the repair patch, cluster units, bootstrap seed,
premise gates, and leakage rules are unchanged. The premise gate's "official-configuration
pipeline completes on 10 pre-fixed smoke images" now refers to the GT-mask front end for
the primary arms.

## A3. Provenance

Both front ends write the same record schema; each arm's JSON carries a
`detection_source` field (`gt_mask` or `maskrcnn`) so no downstream analysis can mix them
silently.
