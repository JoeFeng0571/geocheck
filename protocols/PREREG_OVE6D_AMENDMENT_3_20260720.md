# Amendment 3 to `PREREG_OVE6D_DEGRADATION_20260720.md`

Filed 2026-07-20 after the seven preregistered arms completed. **This amendment corrects an
error in our own preregistered patch specification, not in the released system, and not in
response to an unfavourable result.** The corrected arm is added; the original arm's
outcome is retained and reported.

## A3.1 What §4 specified, and why it was wrong

Preregistration §4 defined the repair family as: *"the repair arm zeroes `x[0:3]`
immediately after the solve, before the transformation is composed."*

That is **projection after an unrestricted solve**, which is not the restricted estimator
the theory prescribes. In `estimate_rigid_body_transformation`, the design matrix has
rotation generators in columns 0–2 and surface normals (translation) in columns 3–5, and

```
x = argmin_x || A x - b ||        (joint solve over all six DoF)
```

The translation block of that joint solution is the translation *that accompanies the
fitted rotation*. Zeroing the rotation block while keeping that translation yields a step
that belongs to neither family. The nested-nuisance monotonicity proposition in our own
supplement is stated for

```
x_restricted = argmin_{x : x[0:3] = 0} || A x - b ||     (re-solve inside the subfamily)
```

which is `x[3:6] = lstsq(A[:, 3:6], b)`. These coincide only when the rotation and
translation columns are orthogonal, which they are not.

## A3.2 Measured consequence of the mis-specified arm

The arm as preregistered (`repair_transonly`, 320 iters / 4000 corr) does not merely fail
to repair — it **diverges**: mean hypothesis spread 21.24 (versus 0.15 at the same dose),
ADD(-S)@0.1d recall **0.000**, and 75.7% of hypotheses rendering to an empty mask. Iterating
an inconsistent step 320 times translates the object out of view. This is retained in the
record as a cautionary datum about the difference between projecting a fit and restricting
a fit — it is *not* evidence about the repair the theory proposes.

## A3.3 Corrected arm

`repair_restricted`: same dose (320 iters / 4000 corr), same everything else; the patch now
re-solves least squares using only the translation columns:

```python
if TRANSLATION_ONLY:
    x_t, *_ = np.linalg.lstsq(A_np[:, 3:6], b_np, rcond=None)
    x = torch.tensor([0., 0., 0., *x_t])
```

A second corrected arm `repair_restricted_official` (20 iters / 1000 corr) is added to
separate "the restriction is harmful" from "320 iterations of any restricted step drift".

Endpoints, cluster units, seed, and every other rule are unchanged. Both corrected arms are
labelled post-hoc-corrected in the report; neither is presented as a preregistered
confirmation.

## A3.4 Why this does not change the primary conclusion

P1 was already falsified by the six ICP-dose arms, which do not involve the repair patch at
all (1,572 paired detections; the only significant paired effect runs opposite to the
prediction). The repair arms address P3 only. Correcting them cannot revive P1 and is not
attempted for that purpose.
