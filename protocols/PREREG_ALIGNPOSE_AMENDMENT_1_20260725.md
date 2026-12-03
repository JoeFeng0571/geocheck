# Amendment 1 to PREREG_ALIGNPOSE_COLLAPSE_20260725

Filed 2026-07-25, **before any target score was computed**. Amends preregistration
SHA-256 `4dfa0ce47bb153853eba8b7ea498464cac94424af1092ffade43a595719801ee`.

Both changes were forced by reading the released implementation, not by seeing any result.

## A1.1 Perturbation frame: camera → world

**Original (§3):** rotations "about camera x and y through the object centroid", translations
"along camera x, y, z" — inherited verbatim from our single-view T-LESS/TYO-L protocol.

**Problem:** AlignPose refines one world-frame pose against *many* calibrated views
simultaneously (`refinement_pipeline.py:63-111`). With several cameras per scene there is no unique
"camera frame", so the original wording does not define a candidate.

**Amended:** perturbations are applied in the **world frame** in which the refiner operates —
rotations about world x and y through the object's own centre, translations along world x, y, z.
Magnitudes are unchanged (±5°, ±10°, ±20°; ±0.5 cm, ±2 cm, ±4 cm).

This changes the coordinate frame only. It does not change what counts as reference or opposed, and
it does not touch the decision rule in §4.

## A1.2 Iteration ladder from one trajectory instead of four runs

**Original (§2):** the ladder runs the refiner separately at `num_iters` ∈ {5, 30, 120, 300}.

**Observation:** `run_mv_refinement` receives the full per-iteration cost trajectory from the
wrapper and reads only its endpoints — `initial_costs = costs[0]`, `final_costs = costs[-1]`
(`refinement_pipeline.py:101-102`). Levenberg-Marquardt here is deterministic and strictly
sequential, so the first *i* iterations of a 300-iteration run are bit-identical to a run configured
with `num_iters = i`. The score after *i* iterations is therefore `1 - mean(costs[i])`.

**Amended:** run once at `num_iters = 300` per candidate and read the ladder off the trajectory at
i ∈ {0, 5, 30, 120, 300}, where i=0 is the pre-refine arm and i=30 is the released configuration.
This is a 4× reduction in compute for an identical quantity.

**Verification required before the ladder is reported:** for one object, additionally run the
refiner configured at `num_iters = 30` and confirm its `final_costs` equals `costs[30]` from the
300-iteration trajectory to floating-point tolerance. If they differ, this amendment is void and
the ladder reverts to four separate runs. The check is reported either way.

## Unchanged

Arms, endpoints, tie threshold (`|Δs| < 1e-6`), the object-cluster bootstrap, the premise gate, the
`failed=True` exclusion, and the GREEN/AMBER/RED decision rule are all unchanged. No target score
had been computed when this amendment was written.

## Scope note

The available object representations on the compute box (built 2026-07-22 from the same commit
`acbd76da8d4845d197769b8b92e91c6b18785541`) cover T-LESS objects 1–7 completely; object 8 is a
partial artifact of an interrupted run and is excluded. The smoke run therefore uses objects 1–5 and
the extension uses 1–7, rather than an arbitrary five.
