# Fine-Angle Resolution Sensitivity — T-LESS and TYO-L

Date: 2026-07-22, written and frozen **before any 10-degree score is computed**.
Status: **exploratory sensitivity on already-opened populations.** This is not confirmatory
evidence and does not enter the claim ledger's confirmatory tier.

## Question

The confirmatory tests scored candidates at a single coarse magnitude (4 cm, 20 degrees). Three
independent reviews asked whether the readout hierarchy survives a finer candidate set. This runs
the identical frozen pipeline at **10 degrees**, changing nothing else.

## Why 10 degrees and not 5

The angle grid is fixed **now**, on documented power grounds computed from the already-opened
20-degree margins, not from any 10-degree outcome.

Treating `score(opposed) - score(reference)` as `signal(theta) + noise`, with signal approximately
linear in theta near zero and the noise term independent of theta, and conservatively attributing
the entire observed spread to noise:

| readout | observed @20 deg | conservative floor @10 deg | conservative floor @5 deg |
|---|---|---|---|
| T-LESS dense | .949 | ~.794 | ~.659 |
| T-LESS covariance | .861 | ~.656 | ~.580 |
| TYO-L dense | 1.000 | ~.745 | ~.629 |
| TYO-L covariance | .926 | ~.670 | ~.587 |

The implied TYO-L dense-minus-covariance increment at 5 degrees is ~+.042 at n≈312, which this
design is not powered to resolve. **5 degrees is excluded from the grid before any score exists.**
Excluding an underpowered condition at design time is a power decision; dropping it after seeing
its result would be selection, and is forbidden below.

## What is run

`run_fine_angle.py`, which:

1. asserts the two frozen runners hash to the values recorded in the 20-degree artifacts
   (`0d707e2a...` T-LESS, `72b7a40b...` TYO-L) and **never edits them**;
2. rebinds `run_tless_boundary.ROTATION` to 10 degrees;
3. asserts the realized rotation angle recovered from `candidate_deltas` is 10.000 degrees, for
   both runners, before any scene is read;
4. runs both datasets unchanged and writes `results_20260722_{tless,tyol}_fine10.json`.

Translation candidates stay at 4 cm. Everything else — pair selection, gates, caps, seeds,
readouts — is inherited by import.

## Analysis

The existing frozen analysis scripts, unmodified, with their existing bootstrap seeds.
Primary readouts: tie-aware candidate accuracy on rotation candidates for centroid, covariance,
moments 2--4 (TYO-L) and dense; and the paired dense-minus-covariance increment with
scene-cluster bootstrap CI.

## Reporting rules — both outcomes fixed in advance

Let `D10` be the paired dense-minus-covariance increment at 10 degrees (T-LESS), and its TYO-L
counterpart against moments 2--4.

- **Outcome A — increment holds** (CI excludes zero on at least one dataset): report the 10-degree
  row beside the 20-degree row in the main text, labelled exploratory. State whether the increment
  grew or shrank, using the measured value, not the prediction above.
- **Outcome B — increment does not hold** (CI includes zero on both datasets): report it in
  Limitations as a bounded-resolution finding: the confirmatory increment is established at 20
  degrees and does not resolve at 10 on these populations. It is **not** permitted to omit this
  outcome, because the run will have been executed and its result known.
- **Outcome C — degenerate** (more than 20% of rotation candidates excluded by the existing
  `model_surface_equivalent_below_1mm` gate, so the populations are no longer comparable): report
  `INCONCLUSIVE` with the exclusion rate, and make no resolution claim in either direction.

The centroid is not a test. Its exact tie is algebraic and holds at every angle; the measured
value is a control, and any deviation from .500 beyond floating-point noise invalidates the run.

## Prohibited

- Editing either frozen runner, or any analysis script.
- Adding, removing or re-cutting scenes, pairs or objects.
- Running any angle not named above.
- Reporting Outcome A while suppressing a computed Outcome B.
