# Amendment: ITODD zero-coverage analysis totality

Date: 2026-07-20 +08:00

The frozen ITODD data stages completed with one official validation scene and zero
VGGT-qualified pairs. Before running the analysis stage, this exposed a totality bug:
the implementation evaluated the mask-robustness comparisons even after the premise
gate had failed, causing a comparison between `None` and a numeric threshold.

This amendment makes one mechanical change. Mask robustness is evaluated only when the
premise gate is satisfied, and absent estimates are checked before numeric comparisons.
For an unmet premise, mask robustness is `false` and the binding primary status remains
`premise_not_met`, exactly as specified in the frozen protocol. No data, pair, mask,
backbone, score, threshold, interval, or statistical gate is changed.

The score artifacts retain the frozen data-runner SHA-256
`2A173E9CC7A19491D1AF113F3A552628A59310F5C4C3DF0426853FC34D18A72B`.
The amended analysis records that hash, its own runner hash, and this amendment's hash
separately so the data and analysis code remain distinguishable.
