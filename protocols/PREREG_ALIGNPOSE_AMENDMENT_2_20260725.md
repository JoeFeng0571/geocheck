# Amendment 2 to PREREG_ALIGNPOSE_COLLAPSE_20260725

Filed 2026-07-25 after the premise gates and the noise-floor measurement, **before the primary
endpoint was computed on the full candidate set**. Amends preregistration
SHA-256 `4dfa0ce47bb153853eba8b7ea498464cac94424af1092ffade43a595719801ee`.

## A2.1 Premise gates: all passed

Measured on 4 (scene, group, object) cases, T-LESS objects available on the box, 3 repeats each
(`ap_noise.json`):

| Gate | Requirement | Measured | Verdict |
|---|---|---|---|
| Environment | torch CUDA + EGL | both smoke tests pass | PASS |
| Refinement converges | `final < initial` | 4/4 cases | PASS |
| Signal exists pre-optimization | pre-refine accuracy > .500 | 1.00 on 5° candidates | PASS |

The experiment may therefore proceed. No reserve dataset was needed.

## A2.2 Tie threshold: 1e-6 → 2e-4, forced by the measured noise floor

**Original (§4):** ties declared at `|Δs| < 1e-6`.

**Measurement:** repeating an *identical* candidate three times gives a run-to-run spread of
median 3.26e-05 and **max 1.10e-04** (`ap_noise.json`). The spread is already present at iteration 0,
i.e. before any optimization, so its source is nondeterminism in DINOv2 feature extraction and crop
interpolation, not the optimizer.

The frozen threshold is therefore an order of magnitude *below* the pipeline's own reproducibility.
At 1e-6, two candidates whose scores differ only by GPU jitter would be recorded as reliably
ordered. That is not a defensible reading of the selector.

**Amended:** ties are declared at `|Δs| < 2e-4` (≈2× the largest observed run-to-run spread).

**Conflict of interest, stated explicitly:** a larger tie threshold makes ties more frequent, which
makes a *collapse* verdict easier to reach — the direction favouring our hypothesis. To keep that
from being a free parameter, **every primary result is reported at both thresholds**, the frozen
1e-6 and the noise-corrected 2e-4, side by side. If the verdict differs between them, the weaker
verdict is the one reported.

The threshold change is driven by a measurement that never compares reference against opposed, so it
is not outcome-dependent.

## A2.3 Amendment 1's ladder check: resolved in favour of the trajectory reading

The check gave `|traj300[30] − run30_final| = 1.99e-05`. That is *inside* the measured run-to-run
band (median 3.3e-05, max 1.1e-04), so it reflects pipeline nondeterminism rather than a difference
between reading the ladder off one trajectory and configuring separate runs. Amendment 1 stands.

## A2.4 Disclosure: an early look at the primary quantity

The premise script also printed post-refine accuracy on the 5° candidates of those 4 cases, so we
saw `post_acc = 1.00` there before the full run. We record rather than conceal this:

- It is 4 cases and 16 candidates, all at the smallest rotation magnitude.
- It points toward **RED** (no collapse): refinement reduced its own objective by only 0.002–0.004
  from an initial ≈0.39–0.40, i.e. the optimizer barely moves the candidates, so they are not being
  drawn into a shared basin.
- No analysis choice was made after seeing it. Arms, endpoints, clustering, bootstrap, and the
  decision rule are unchanged; the only amended quantity is the tie threshold, which was fixed by
  the noise measurement above and is reported at both values regardless.

If the full run confirms RED, the manuscript reports that AlignPose's selector satisfies
Proposition 1's conditions at source level yet does **not** exhibit a realized collapse under this
protocol — the same two-sided treatment the OVE6D ladder received after falsifying its own
preregistered prediction.
