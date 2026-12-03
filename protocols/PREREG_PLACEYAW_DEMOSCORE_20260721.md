# Preregistration: GeoCheck versus official Demo-SCORE on PlaceYaw

Version: 1.0  
Frozen: 2026-07-19, before collecting any new online rollout or producing any
Demo-SCORE score.

## 1. Question and comparator fidelity

This is a development-benchmark strong-baseline confrontation, not independent
confirmation. Use the official Demo-SCORE repository commit
`b82a5ece97b8975643b14703734afa8f24ab7b0a` and its unmodified
`TransformerClassifier` class (`demo_score/models.py` SHA-256
`A9831A13F0143B3D4CE784C00E5716C028F0C8BF1A254C17C82855D2C1B74CF9`).
The repository explicitly permits adding a new dataset
adapter. Our adapter supplies PlaceYaw action trajectories (`7-D`, as in its `robodiff`
format); it does not replace the official model with a project-specific classifier.

Demo-SCORE is granted its defining information advantage: labeled online policy
rollouts. GeoCheck remains zero-training and zero-online-label. The comparison asks
whether GeoCheck's downstream policy advantage survives a recognized, stronger
task-specific curation method, not which method has equal cost.

## 2. Frozen pool, budget, and policy

Use the existing `full` PlaceYaw pool of 288 demonstrations, the existing
`pd_ee_delta_pose` observations/actions, and only episodes with `planfail == 0`. The keep
budget is the already frozen `k=130`; its value equals the benchmark's valid-clean count
but no per-demonstration corruption or success label enters Demo-SCORE selection.

All downstream arms use the exact existing BC MLP (`46-256-256-7`), observation
normalization, Adam `1e-3`, 300 epochs, batch 512, state-noise standard deviation `0.2`,
`pd_ee_delta_pose`, 200 environment steps, 30 evaluations per seed, and policy seeds
`1..16`. Only the selected demonstration indices differ.

## 3. Online data for Demo-SCORE

Train one base BC on all valid demonstrations with seed `31415`, retaining checkpoints
after epochs `25, 75, 150, 300`. From each checkpoint collect exactly 50 frozen-policy
rollouts (200 total) with environment seeds
`910000 + 1000 * checkpoint_index + episode_index`. Record the 7-D action trajectory and
the environment's final binary success. Continue to 200 steps unless the environment
terminates; if it terminates, repeat the last action to obtain a fixed 200-step classifier
input. No rollout is replaced and no checkpoint is added for class balance.

These 200 labeled online rollouts are the complete Demo-SCORE supervision budget.

## 4. Classifier and selection

Use official `TransformerClassifier(input_dim=7, model_dim=8, num_heads=2,
num_layers=2, max_seq_len=200, dropout_prob=0.3, dim_feedforward=8)`. Use four
leave-one-checkpoint-out folds. For each fold, train on 150 rollouts with AdamW
`lr=1e-4`, weight decay `0.1`, batch 32, for 200 epochs; retain the epoch with minimum
held-checkpoint binary cross-entropy. Fold seeds are `700,701,702,703`. No architecture,
threshold, class weight, epoch count, or fold is selected after labels are opened.

Score every valid original demonstration with each fold model using its first 200
actions, padding a shorter trajectory by repeating its last action. Average the four
success probabilities. Keep the 130 largest scores, breaking ties by smaller original
index. Demo labels may be opened only after indices are frozen, for purity reporting.

## 5. Downstream inference and binding outcomes

Train/evaluate the selected arm for seeds `1..16` under Section 2. Compare its paired
success rates with the archived GeoCheck arm for the same seeds and 30 evaluation seeds.
Use a paired seed bootstrap with 100,000 replicates, seed `20260721`, and report the 95%
percentile interval of `GeoCheck - Demo-SCORE`. Also report an exact two-sided sign test
over nonzero paired seed differences, selection purity, online class balance, classifier
held-checkpoint AUROC per fold, and all 16 raw rates.

- **GeoCheck superiority:** lower 95% bound is above zero.
- **Parity:** interval contains zero.
- **Demo-SCORE superiority:** upper 95% bound is below zero.

No subset, seed, checkpoint, rollout, classifier fold, or alternate keep count may
replace a negative result. If Demo-SCORE wins, the paper must stop claiming downstream
method superiority and instead state the cost/information tradeoff. If GeoCheck wins, the
claim remains restricted to this controlled benchmark and must disclose Demo-SCORE's 200
online labels.

## 6. Interface exclusions

FAIL-Detect, SAFE, Sentinel, and FIPER require the evaluated policy's internal features,
action distribution, or sampled action chunks. The saved Guardian endpoint benchmark
does not contain those quantities. They are `not executable under the same archived
input interface`, not weak baselines to be proxied. Guardian already includes the
runnable I-FailSense and zero-shot 7B VLM comparisons on identical episodes.
