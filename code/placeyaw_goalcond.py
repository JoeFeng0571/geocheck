"""Goal-conditioned curator control for PlaceAtYaw (five resumable stages).

Governed by PREREG_PLACEYAW_GOALCOND_20260721.md. Everything except the per-timestep input
vector is inherited unchanged from the executed official arm by importing its frozen runner.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from placeyaw_demoscore_official import (  # noqa: E402
    CHECKPOINTS, DEVICE, EXPECTED_COMMIT, EXPECTED_MODELS_SHA256, KEEP,
    ONLINE_PER_CHECKPOINT, POLICY_SEEDS, TRAJECTORY_STEPS,
    fixed_trajectory, load_pool, obs_numpy, sha256, train_checkpoints,
    train_policy, verify_official_repo,
)

PROTOCOL = Path(__file__).resolve().parents[1] / "PREREG_PLACEYAW_GOALCOND_20260721.md"
PARENT_RUNNER = Path(__file__).resolve().parent / "placeyaw_demoscore_official.py"
ARMS = ("G0", "G1", "G2")
PERM_SEED = 20260722
BOOTSTRAP_SEED = 20260721
PROBE_SEEDS = (910000, 911000, 912000, 913000, 914000)
GOAL_DIM = 4
# Preregistered decision thresholds (PREREG sec.4). Do not edit after the first score exists.
ARCHIVED_OFFICIAL_DELTA = 0.3208
SUPPORT_MAX_DELTA = 0.16
REFUTE_WITHIN = 0.08


def frozen_hashes():
    return {"protocol_sha256": sha256(PROTOCOL), "runner_sha256": sha256(__file__),
            "parent_runner_sha256": sha256(PARENT_RUNNER)}


def check_hashes(payload):
    for key, value in frozen_hashes().items():
        if str(payload[key]) != value:
            raise RuntimeError(f"artifact {key} mismatch: frozen chain broken")


def fixed_seq(array, steps=TRAJECTORY_STEPS):
    """Length-normalise a (T, d) trajectory exactly as the parent runner does for actions."""
    array = np.asarray(array, np.float32)
    if array.ndim != 2 or len(array) == 0:
        raise ValueError("trajectory must be a nonempty matrix")
    if len(array) >= steps:
        return array[:steps]
    padding = np.repeat(array[-1:], steps - len(array), axis=0)
    return np.concatenate((array, padding), axis=0)


def make_env(c01):
    os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
    sys.path.insert(0, str(c01))
    import gymnasium as gym
    import placeyaw_pool  # noqa: F401
    return gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state",
                    control_mode="pd_ee_delta_pose")


def goal_encoding(goal_xy, goal_yaw):
    return np.array([float(goal_xy[0]), float(goal_xy[1]),
                     float(np.cos(goal_yaw)), float(np.sin(goal_yaw))], np.float32)


# ---------------------------------------------------------------- stage 1: probe

def probe(c01, output):
    """Locate the four goal columns inside the flattened state observation (PREREG sec.5.2)."""
    env = make_env(c01)
    found = []
    for seed in PROBE_SEEDS:
        env.reset(seed=int(seed))
        unwrapped = env.unwrapped
        target = goal_encoding(unwrapped.goal_xy, unwrapped.goal_yaw)
        observation = obs_numpy(env)
        hits = [i for i in range(len(observation) - GOAL_DIM + 1)
                if np.allclose(observation[i:i + GOAL_DIM], target, atol=1e-5)]
        if len(hits) != 1:
            raise RuntimeError(f"goal encoding not uniquely locatable at seed {seed}: {hits}")
        found.append((hits[0], len(observation)))
    env.close()
    if len(set(found)) != 1:
        raise RuntimeError(f"goal index unstable across probe seeds: {sorted(set(found))}")
    index, obs_dim = found[0]
    payload = {"schema": "placeyaw_goalcond_probe_v1", **frozen_hashes(),
               "goal_index": int(index), "obs_dim": int(obs_dim),
               "probe_seeds": list(PROBE_SEEDS)}
    Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------- stage 2: collect

@torch.no_grad()
def rollout_recording(model, mean, std, env, seed):
    """Byte-for-byte the parent rollout, additionally retaining the observations it already forms.

    No extra RNG is drawn, so the emitted actions must equal the frozen artifact; stage 2
    hard-stops if they do not.
    """
    env.reset(seed=int(seed))
    actions, observations = [], []
    for _ in range(TRAJECTORY_STEPS):
        raw = obs_numpy(env)
        observation = torch.tensor(raw, device=DEVICE)[None]
        action = model((observation - mean) / std)[0].cpu().numpy()
        action = np.clip(action, -1, 1).astype(np.float32)
        actions.append(action)
        observations.append(raw)
        _, _, terminated, truncated, _ = env.step(action)
        if bool(terminated) or bool(truncated):
            break
    evaluation = env.unwrapped.evaluate()
    return (fixed_trajectory(np.asarray(actions)), fixed_seq(np.asarray(observations)),
            int(evaluation["success"].item()))


def collect(c01, frozen_online, output, tag="full"):
    env = make_env(c01)
    pool = load_pool(c01, tag, include_labels=False)
    valid = np.where(pool["valid"])[0]
    model, mean, std, checkpoints = train_checkpoints(
        pool["observations"], pool["actions"], valid)
    trajectories, observations, labels, groups, seeds, goals = [], [], [], [], [], []
    for group, epoch in enumerate(CHECKPOINTS):
        model.load_state_dict(checkpoints[epoch]); model.eval()
        for episode in range(ONLINE_PER_CHECKPOINT):
            seed = 910000 + 1000 * group + episode
            trajectory, observation, success = rollout_recording(model, mean, std, env, seed)
            unwrapped = env.unwrapped
            trajectories.append(trajectory); observations.append(observation)
            labels.append(success); groups.append(group); seeds.append(seed)
            goals.append(goal_encoding(unwrapped.goal_xy, unwrapped.goal_yaw))
    env.close()

    trajectories = np.stack(trajectories)
    labels = np.asarray(labels, np.int8)
    groups = np.asarray(groups, np.int8)
    seeds = np.asarray(seeds)

    # PREREG sec.5.1 -- byte-identity gate against the executed official arm.
    reference = np.load(frozen_online)
    identical = {key: bool(np.array_equal(value, reference[key])) for key, value in
                 (("trajectories", trajectories), ("labels", labels),
                  ("groups", groups), ("seeds", seeds))}
    if not all(identical.values()):
        raise RuntimeError(f"re-collection is not byte-identical to the frozen artifact: {identical}"
                           " -- reported as a determinism finding; no arm may be scored")

    np.savez_compressed(output, schema="placeyaw_goalcond_online_v1",
                        trajectories=trajectories, observations=np.stack(observations),
                        labels=labels, groups=groups, seeds=seeds,
                        goals=np.stack(goals), byte_identical=json.dumps(identical),
                        **frozen_hashes())
    return {"online_rollouts": int(len(labels)), "successes": int(labels.sum()),
            "byte_identical_to_frozen": identical}


# ---------------------------------------------------------------- stage 3: select

def demo_goals(pool, indices, goal_index):
    """Recover each demonstration's goal from its own observations (PREREG sec.5.3)."""
    goals = []
    for index in indices:
        window = np.asarray(pool["observations"][index], np.float32)[:, goal_index:goal_index + GOAL_DIM]
        if window.shape[0] == 0:
            raise RuntimeError(f"demonstration {index} has no observations")
        spread = float(np.abs(window - window[0]).max())
        if spread > 1e-5:
            raise RuntimeError(f"demonstration {index} goal not constant across time ({spread:.2e})")
        goal = window[0]
        norm = float(goal[2] ** 2 + goal[3] ** 2)
        if abs(norm - 1.0) > 1e-5:
            raise RuntimeError(f"demonstration {index} goal yaw not a unit vector ({norm:.6f})")
        goals.append(goal)
    return np.stack(goals)


def derangement(count, seed=PERM_SEED):
    rng = np.random.RandomState(seed)
    while True:
        order = rng.permutation(count)
        if not np.any(order == np.arange(count)):
            return order


def build_inputs(arm, actions, observations, goals, stats=None):
    """The single quantity that varies across arms (PREREG sec.3).

    Returns (inputs, stats). Actions are clipped to [-1,1] at rollout time and the goal encoding
    is O(1), so G0/G1 are fed raw exactly as the official arm feeds actions. G2 ingests raw state,
    whose columns carry arbitrary physical scale; it is standardised with statistics fit on the
    ONLINE trajectories only and reused verbatim for the demonstrations, so that an untrained G2
    cannot be mistaken for an uninformative interface (PREREG sec.3.1).
    """
    steps = actions.shape[1]
    if arm == "G0":
        permuted = goals[derangement(len(goals))]
        return np.concatenate([actions, np.repeat(permuted[:, None, :], steps, axis=1)], axis=2), None
    if arm == "G1":
        return np.concatenate([actions, np.repeat(goals[:, None, :], steps, axis=1)], axis=2), None
    if arm == "G2":
        if observations is None:
            raise RuntimeError("arm G2 requires observation trajectories")
        raw = np.concatenate([observations, actions], axis=2)
        if stats is None:
            mean = raw.reshape(-1, raw.shape[2]).mean(0)
            std = raw.reshape(-1, raw.shape[2]).std(0) + 1e-6
            stats = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
        return ((raw - stats["mean"]) / stats["std"]).astype(np.float32), stats
    raise ValueError(f"unknown arm {arm}")


def make_classifier(classifier_type, input_dim):
    return classifier_type(input_dim, model_dim=8, num_heads=2, num_layers=2,
                           max_seq_len=TRAJECTORY_STEPS, dropout_prob=0.3,
                           dim_feedforward=8).to(DEVICE)


def train_fold(classifier_type, inputs, labels, groups, heldout, seed):
    """Identical schedule to the parent runner; only input_dim differs."""
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_classifier(classifier_type, inputs.shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)
    train = np.where(groups != heldout)[0]; validation = np.where(groups == heldout)[0]
    x = torch.tensor(inputs, device=DEVICE); y = torch.tensor(labels, device=DEVICE).float()
    best_loss, best_state, best_epoch = float("inf"), None, None
    generator = torch.Generator(device=DEVICE); generator.manual_seed(seed)
    for epoch in range(200):
        model.train()
        permutation = train[torch.randperm(len(train), generator=generator, device=DEVICE).cpu().numpy()]
        for start in range(0, len(permutation), 32):
            batch = permutation[start:start + 32]
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy(model(x[batch]), y[batch])
            loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            value = float(torch.nn.functional.binary_cross_entropy(
                model(x[validation]), y[validation]).item())
        if value < best_loss:
            best_loss, best_epoch = value, epoch
            best_state = {key: item.detach().cpu().clone() for key, item in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.inference_mode():
        predictions = model(x[validation]).detach().cpu().numpy()
    auc = (float(roc_auc_score(labels[validation], predictions))
           if len(np.unique(labels[validation])) == 2 else None)
    return model, {"heldout_group": int(heldout), "best_epoch": best_epoch,
                   "heldout_bce": best_loss, "heldout_auroc": auc,
                   "heldout_successes": int(labels[validation].sum())}


def select(c01, arm, online, probe_artifact, official_repo, output, tag="full"):
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    classifier_type = verify_official_repo(official_repo)
    online_payload = np.load(online)
    check_hashes(online_payload)
    if str(online_payload["schema"]) != "placeyaw_goalcond_online_v1":
        raise RuntimeError("unexpected online artifact schema")
    if not all(json.loads(str(online_payload["byte_identical"])).values()):
        raise RuntimeError("online artifact did not pass the byte-identity gate")
    probe_payload = json.loads(Path(probe_artifact).read_text(encoding="utf-8"))
    check_hashes(probe_payload)
    goal_index = int(probe_payload["goal_index"])

    labels = online_payload["labels"]; groups = online_payload["groups"]
    online_inputs, stats = build_inputs(arm, online_payload["trajectories"],
                                        online_payload["observations"], online_payload["goals"])

    pool = load_pool(c01, tag, include_labels=False)
    valid = np.where(pool["valid"])[0]
    demo_actions = np.stack([fixed_trajectory(pool["actions"][index]) for index in valid])
    demo_observations = np.stack([fixed_seq(pool["observations"][index]) for index in valid])
    goals = demo_goals(pool, valid, goal_index)
    if int(demo_observations.shape[2]) != int(probe_payload["obs_dim"]):
        raise RuntimeError("demonstration obs_dim does not match the probed environment obs_dim")
    demo_inputs, _ = build_inputs(arm, demo_actions, demo_observations, goals, stats=stats)
    if demo_inputs.shape[2] != online_inputs.shape[2]:
        raise RuntimeError("demonstration and online input widths disagree")

    demo_tensor = torch.tensor(demo_inputs, device=DEVICE)
    fold_records, fold_scores = [], []
    for heldout in range(4):
        model, record = train_fold(classifier_type, online_inputs, labels, groups,
                                   heldout, 700 + heldout)
        with torch.inference_mode():
            scores = np.concatenate([model(batch).detach().cpu().numpy()
                                     for batch in demo_tensor.split(64)])
        fold_scores.append(scores); fold_records.append(record)
    scores = np.mean(fold_scores, axis=0)
    order = np.lexsort((valid, -scores))
    selected = valid[order[:KEEP]]
    np.savez_compressed(output, schema="placeyaw_goalcond_selection_v1", arm=arm,
                        selected=selected, valid=valid, scores=scores,
                        fold_scores=np.stack(fold_scores),
                        fold_records_json=json.dumps(fold_records),
                        input_dim=int(demo_inputs.shape[2]), goal_index=goal_index,
                        official_commit=EXPECTED_COMMIT,
                        official_models_sha256=EXPECTED_MODELS_SHA256, **frozen_hashes())
    return {"arm": arm, "selected": int(len(selected)), "input_dim": int(demo_inputs.shape[2]),
            "folds": fold_records, "demo_labels_read": False}


# ---------------------------------------------------------------- stage 4: evaluate

def evaluate(c01, selection, output, tag="full"):
    from placeyaw_demoscore_official import rollout
    env = make_env(c01)
    selected_payload = np.load(selection)
    check_hashes(selected_payload)
    if str(selected_payload["schema"]) != "placeyaw_goalcond_selection_v1":
        raise RuntimeError("unexpected selection artifact schema")
    if str(selected_payload["official_commit"]) != EXPECTED_COMMIT:
        raise RuntimeError("selection official commit mismatch")
    arm = str(selected_payload["arm"])
    selected = selected_payload["selected"].astype(int)
    pool = load_pool(c01, tag, include_labels=True)
    valid = np.where(pool["valid"])[0]
    if len(selected) != KEEP or len(np.unique(selected)) != KEEP or not np.isin(selected, valid).all():
        raise RuntimeError(f"selection must contain {KEEP} unique valid demonstrations")
    rates = []
    for seed in POLICY_SEEDS:
        model, mean, std = train_policy(pool["observations"], pool["actions"], selected, seed)
        model.eval()
        successes = sum(rollout(model, mean, std, env, seed * 10000 + episode)[1]
                        for episode in range(30))
        rates.append(successes / 30.0)
    env.close()
    payload = {"schema": "placeyaw_goalcond_evaluation_v1", **frozen_hashes(), "arm": arm,
               "tag": tag, "k": KEEP, "policy_seeds": list(POLICY_SEEDS), "n_eval": 30,
               "input_dim": int(selected_payload["input_dim"]),
               "rates_all": rates, "rates_mean": float(np.mean(rates)),
               "classifier_folds": json.loads(str(selected_payload["fold_records_json"])),
               "selection_purity": float(np.mean(pool["corrupt"][selected] == 0)),
               "pool_clean_base_rate": float(np.mean(pool["corrupt"][valid] == 0)),
               "selected_indices": selected.tolist()}
    Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {key: value for key, value in payload.items() if key != "selected_indices"}


# ---------------------------------------------------------------- stage 5: analyze

def paired_stats(certificate, arm_rates):
    differences = certificate - arm_rates
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = differences[rng.randint(0, len(differences), size=(100000, len(differences)))].mean(1)
    nonzero = differences[np.abs(differences) > 1e-12]
    positive = int(np.sum(nonzero > 0))
    sign_p = (float(binomtest(positive, len(nonzero), 0.5, alternative="two-sided").pvalue)
              if len(nonzero) else 1.0)
    return {"delta_mean": float(differences.mean()),
            "delta_ci95": np.percentile(draws, [2.5, 97.5]).astype(float).tolist(),
            "sign_test_p": sign_p, "seeds_positive": positive,
            "nonzero_seed_count": int(len(nonzero)),
            "paired_difference": differences.tolist()}


def verdict_for(primary, placebo, generous):
    """The preregistered decision rule (PREREG sec.4), applied mechanically.

    Branch order is fixed in advance: placebo confound, then the primary goal-only arm, then the
    generous state+goal arm, then refutation, then indeterminate.
    """
    delta, lower = primary["delta_mean"], primary["delta_ci95"][0]
    if placebo["delta_mean"] < SUPPORT_MAX_DELTA:
        return ("confounded_by_capacity",
                "the permuted-goal placebo also closed the gap, so the extra input columns rather "
                "than goal information may carry the effect; no interface conclusion is drawn")
    if delta < SUPPORT_MAX_DELTA:
        return ("interface_supported",
                "G1 closed at least half the archived +.321 while the placebo did not")
    if generous["delta_mean"] < SUPPORT_MAX_DELTA:
        return ("interface_supported_requires_state",
                "the goal alone did not close the gap but the full observation interface did: the "
                "deficit is still the interface, and sec.5.3 must say the curator needs the state "
                "in which the failure is expressed, not merely the goal")
    if (lower > 0 and generous["delta_ci95"][0] > 0
            and abs(delta - ARCHIVED_OFFICIAL_DELTA) <= REFUTE_WITHIN):
        return ("interface_not_supported",
                "both goal-conditioned arms lose by about the archived margin at the same label "
                "budget; sec.5.3 must be narrowed to the official interface and the causal clause "
                "dropped from the abstract")
    return ("indeterminate",
            "the outcome falls between the preregistered boundaries at this sample size")


def analyze(archive_first, archive_second, evaluations, output):
    first = json.loads(Path(archive_first).read_text(encoding="utf-8"))
    second = json.loads(Path(archive_second).read_text(encoding="utf-8"))
    if first["seeds"] + second["seeds"] != list(POLICY_SEEDS):
        raise RuntimeError("archived GeoCheck seeds do not match the frozen design")
    certificate = np.asarray(first["cert_all"] + second["cert_all"], float)
    if certificate.shape != (len(POLICY_SEEDS),):
        raise RuntimeError("archived certificate rates must cover all 16 seeds")

    arms = {}
    for path in evaluations:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if any(payload.get(key) != value for key, value in frozen_hashes().items()):
            raise RuntimeError(f"{path}: hash mismatch")
        if payload.get("schema") != "placeyaw_goalcond_evaluation_v1":
            raise RuntimeError(f"{path}: unexpected schema")
        if payload.get("policy_seeds") != list(POLICY_SEEDS) or payload.get("n_eval") != 30:
            raise RuntimeError(f"{path}: design does not match the frozen protocol")
        rates = np.asarray(payload["rates_all"], float)
        if rates.shape != (len(POLICY_SEEDS),) or not ((0 <= rates) & (rates <= 1)).all():
            raise RuntimeError(f"{path}: rates must be 16 finite probabilities")
        if payload["arm"] in arms:
            raise RuntimeError(f"{path}: arm {payload['arm']} supplied twice")
        arms[payload["arm"]] = {**paired_stats(certificate, rates),
                                "rates_mean": float(rates.mean()),
                                "input_dim": payload["input_dim"],
                                "selection_purity": payload["selection_purity"],
                                "pool_clean_base_rate": payload["pool_clean_base_rate"],
                                "classifier_folds": payload["classifier_folds"]}
    missing = [arm for arm in ARMS if arm not in arms]
    if missing:
        raise RuntimeError(f"missing arms: {missing}; the decision rule needs G0 and G1")

    verdict, rationale = verdict_for(arms["G1"], arms["G0"], arms["G2"])
    ordering_holds = bool(arms["G2"]["delta_mean"] <= arms["G1"]["delta_mean"] < arms["G0"]["delta_mean"])
    payload = {"schema": "placeyaw_goalcond_analysis_v1", **frozen_hashes(),
               "certificate_all": certificate.tolist(),
               "certificate_mean": float(certificate.mean()),
               "archived_official_delta": ARCHIVED_OFFICIAL_DELTA,
               "preregistered_support_max_delta": SUPPORT_MAX_DELTA,
               "preregistered_refute_within": REFUTE_WITHIN,
               "arms": arms, "primary_arm": "G1", "placebo_arm": "G0",
               "predicted_ordering_G2_le_G1_lt_G0": ordering_holds,
               "verdict": verdict, "verdict_rationale": rationale}
    Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"verdict": verdict, "rationale": rationale,
            "deltas": {arm: arms[arm]["delta_mean"] for arm in ARMS},
            "ordering_holds": ordering_holds}


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="stage", required=True)
    probe_parser = sub.add_parser("probe")
    probe_parser.add_argument("--c01", type=Path, required=True)
    probe_parser.add_argument("--output", type=Path, required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--c01", type=Path, required=True)
    collect_parser.add_argument("--frozen-online", type=Path, required=True)
    collect_parser.add_argument("--output", type=Path, required=True)
    collect_parser.add_argument("--tag", default="full")
    select_parser = sub.add_parser("select")
    select_parser.add_argument("--c01", type=Path, required=True)
    select_parser.add_argument("--arm", required=True, choices=ARMS)
    select_parser.add_argument("--online", type=Path, required=True)
    select_parser.add_argument("--probe", type=Path, required=True)
    select_parser.add_argument("--official-repo", type=Path, required=True)
    select_parser.add_argument("--output", type=Path, required=True)
    select_parser.add_argument("--tag", default="full")
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--c01", type=Path, required=True)
    eval_parser.add_argument("--selection", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.add_argument("--tag", default="full")
    analysis_parser = sub.add_parser("analyze")
    analysis_parser.add_argument("--archive-first", type=Path, required=True)
    analysis_parser.add_argument("--archive-second", type=Path, required=True)
    analysis_parser.add_argument("--evaluations", type=Path, nargs="+", required=True)
    analysis_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "probe":
        result = probe(args.c01, args.output)
    elif args.stage == "collect":
        result = collect(args.c01, args.frozen_online, args.output, args.tag)
    elif args.stage == "select":
        result = select(args.c01, args.arm, args.online, args.probe,
                        args.official_repo, args.output, args.tag)
    elif args.stage == "evaluate":
        result = evaluate(args.c01, args.selection, args.output, args.tag)
    else:
        result = analyze(args.archive_first, args.archive_second, args.evaluations, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
