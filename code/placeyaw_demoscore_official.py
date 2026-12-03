"""Frozen PlaceYaw adapter for official Demo-SCORE (four resumable stages)."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score


EXPECTED_COMMIT = "b82a5ece97b8975643b14703734afa8f24ab7b0a"
EXPECTED_MODELS_SHA256 = "37E3F724DF25C15D317CC33BA5CE7DFD2ECEA87AC9FBAA9952BB978674CD8687"
PROTOCOL = Path(__file__).resolve().parents[1] / "PREREG_PLACEYAW_DEMOSCORE_20260721.md"
SOURCE_HASH_AMENDMENT = Path(__file__).resolve().parents[1] / "AMENDMENT_PLACEYAW_DEMOSCORE_SOURCE_HASH_20260720.md"
CHECKPOINTS = (25, 75, 150, 300)
ONLINE_PER_CHECKPOINT = 50
TRAJECTORY_STEPS = 200
KEEP = 130
POLICY_SEEDS = tuple(range(1, 17))
DEVICE = "cuda"


class BC(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(),
                                     nn.Linear(256, 256), nn.ReLU(),
                                     nn.Linear(256, output_dim))

    def forward(self, value):
        return self.network(value)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def frozen_hashes():
    return {"protocol_sha256": sha256(PROTOCOL), "runner_sha256": sha256(__file__),
            "source_hash_amendment_sha256": sha256(SOURCE_HASH_AMENDMENT)}


def verify_official_repo(repo):
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != EXPECTED_COMMIT:
        raise RuntimeError(f"Demo-SCORE commit {commit} != frozen {EXPECTED_COMMIT}")
    model_path = Path(repo) / "demo_score" / "demo_score" / "models.py"
    if sha256(model_path) != EXPECTED_MODELS_SHA256:
        raise RuntimeError("official Demo-SCORE models.py hash mismatch")
    package_root = Path(repo) / "demo_score"
    sys.path.insert(0, str(package_root))
    from demo_score.models import TransformerClassifier
    return TransformerClassifier


def load_pool(c01, tag="full", include_labels=False):
    import h5py
    path = Path(c01) / f"pyrec_{tag}" / f"pyrec_{tag}.state.pd_ee_delta_pose.physx_cpu.h5"
    observations, actions = [], []
    with h5py.File(path, "r") as handle:
        keys = sorted(handle.keys(), key=lambda value: int(value.split("_")[1]))
        for key in keys:
            action = handle[key]["actions"][:].astype(np.float32)
            observation = handle[key]["obs"][:len(action)].astype(np.float32)
            observations.append(observation); actions.append(action)
    labels = np.load(Path(c01) / f"placeyaw_labels_{tag}.npz")
    result = {"observations": observations, "actions": actions,
              "valid": labels["planfail"] == 0}
    if include_labels:
        result.update({"corrupt": labels["corrupt"], "success": labels["succ"]})
    return result


def fixed_trajectory(actions, steps=TRAJECTORY_STEPS):
    actions = np.asarray(actions, np.float32)
    if actions.ndim != 2 or len(actions) == 0:
        raise ValueError("trajectory must be a nonempty matrix")
    if len(actions) >= steps:
        return actions[:steps]
    padding = np.repeat(actions[-1:], steps - len(actions), axis=0)
    return np.concatenate((actions, padding), axis=0)


def initialize_bc(observations, actions, indices, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.concatenate([observations[index] for index in indices]), device=DEVICE)
    y = torch.tensor(np.concatenate([actions[index] for index in indices]), device=DEVICE)
    mean, std = x.mean(0, keepdim=True), x.std(0, keepdim=True) + 1e-6
    model = BC(x.shape[1], y.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    return model, optimizer, x, y, mean, std


def train_checkpoints(observations, actions, indices, seed=31415):
    model, optimizer, x, y, mean, std = initialize_bc(observations, actions, indices, seed)
    checkpoints = {}
    for epoch in range(1, max(CHECKPOINTS) + 1):
        permutation = torch.randperm(len(x), device=DEVICE)
        for start in range(0, len(x), 512):
            batch = permutation[start:start + 512]
            xb = (x[batch] - mean) / std + 0.2 * torch.randn_like(x[batch])
            optimizer.zero_grad()
            ((model(xb) - y[batch]) ** 2).mean().backward()
            optimizer.step()
        if epoch in CHECKPOINTS:
            checkpoints[epoch] = {key: value.detach().cpu().clone()
                                  for key, value in model.state_dict().items()}
    return model, mean, std, checkpoints


def obs_numpy(env):
    value = env.unwrapped.get_obs()
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, np.float32).ravel()


@torch.no_grad()
def rollout(model, mean, std, env, seed):
    env.reset(seed=int(seed)); actions = []
    for _ in range(TRAJECTORY_STEPS):
        observation = torch.tensor(obs_numpy(env), device=DEVICE)[None]
        action = model((observation - mean) / std)[0].cpu().numpy()
        action = np.clip(action, -1, 1).astype(np.float32)
        actions.append(action)
        _, _, terminated, truncated, _ = env.step(action)
        if bool(terminated) or bool(truncated):
            break
    evaluation = env.unwrapped.evaluate()
    success = int(evaluation["success"].item())
    return fixed_trajectory(np.asarray(actions)), success


def collect(c01, output, tag="full"):
    os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
    sys.path.insert(0, str(c01))
    import gymnasium as gym
    import placeyaw_pool  # noqa: F401
    pool = load_pool(c01, tag, include_labels=False)
    valid = np.where(pool["valid"])[0]
    model, mean, std, checkpoints = train_checkpoints(
        pool["observations"], pool["actions"], valid)
    env = gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state",
                   control_mode="pd_ee_delta_pose")
    trajectories, labels, groups, seeds = [], [], [], []
    for group, epoch in enumerate(CHECKPOINTS):
        model.load_state_dict(checkpoints[epoch]); model.eval()
        for episode in range(ONLINE_PER_CHECKPOINT):
            seed = 910000 + 1000 * group + episode
            trajectory, success = rollout(model, mean, std, env, seed)
            trajectories.append(trajectory); labels.append(success); groups.append(group); seeds.append(seed)
    env.close()
    np.savez_compressed(output, schema="placeyaw_demoscore_online_v1",
                        trajectories=np.stack(trajectories), labels=np.asarray(labels, np.int8),
                        groups=np.asarray(groups, np.int8), seeds=np.asarray(seeds),
                        checkpoints=np.asarray(CHECKPOINTS), **frozen_hashes())
    return {"online_rollouts": len(labels), "successes": int(np.sum(labels)),
            "per_checkpoint_successes": [int(np.sum(np.asarray(labels)[np.asarray(groups) == group]))
                                         for group in range(len(CHECKPOINTS))]}


def make_classifier(classifier_type):
    return classifier_type(7, model_dim=8, num_heads=2, num_layers=2,
                           max_seq_len=TRAJECTORY_STEPS, dropout_prob=0.3,
                           dim_feedforward=8).to(DEVICE)


def validate_online_artifact(payload):
    if str(payload["schema"]) != "placeyaw_demoscore_online_v1":
        raise RuntimeError("unexpected online artifact schema")
    trajectories, labels, groups, seeds = (payload[key] for key in
                                            ("trajectories", "labels", "groups", "seeds"))
    expected_groups = np.repeat(np.arange(len(CHECKPOINTS)), ONLINE_PER_CHECKPOINT)
    expected_seeds = np.concatenate([
        910000 + 1000 * group + np.arange(ONLINE_PER_CHECKPOINT)
        for group in range(len(CHECKPOINTS))])
    if trajectories.shape != (len(expected_groups), TRAJECTORY_STEPS, 7):
        raise RuntimeError("online trajectories do not match the frozen 200 x 200 x 7 design")
    if labels.shape != (len(expected_groups),) or not np.isin(labels, (0, 1)).all():
        raise RuntimeError("online labels must be 200 binary outcomes")
    if not np.array_equal(groups, expected_groups):
        raise RuntimeError("online checkpoint groups do not match the frozen design")
    if not np.array_equal(seeds, expected_seeds):
        raise RuntimeError("online environment seeds do not match the frozen design")
    if not np.array_equal(payload["checkpoints"], np.asarray(CHECKPOINTS)):
        raise RuntimeError("online checkpoints do not match the frozen design")


def train_fold(classifier_type, trajectories, labels, groups, heldout, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_classifier(classifier_type)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)
    train = np.where(groups != heldout)[0]; validation = np.where(groups == heldout)[0]
    x = torch.tensor(trajectories, device=DEVICE); y = torch.tensor(labels, device=DEVICE).float()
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
            value = float(torch.nn.functional.binary_cross_entropy(model(x[validation]), y[validation]).item())
        if value < best_loss:
            best_loss, best_epoch = value, epoch
            best_state = {key: item.detach().cpu().clone() for key, item in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.inference_mode():
        predictions = model(x[validation]).detach().cpu().numpy()
    auc = (float(roc_auc_score(labels[validation], predictions))
           if len(np.unique(labels[validation])) == 2 else None)
    return model, {"heldout_group": heldout, "best_epoch": best_epoch,
                   "heldout_bce": best_loss, "heldout_auroc": auc,
                   "heldout_successes": int(labels[validation].sum())}


def select(c01, online, official_repo, output, tag="full"):
    classifier_type = verify_official_repo(official_repo)
    online_payload = np.load(online)
    expected = frozen_hashes()
    for key, value in expected.items():
        if str(online_payload[key]) != value:
            raise RuntimeError(f"online artifact {key} mismatch")
    validate_online_artifact(online_payload)
    trajectories, labels, groups = (online_payload[key] for key in ("trajectories", "labels", "groups"))
    pool = load_pool(c01, tag, include_labels=False)
    valid = np.where(pool["valid"])[0]
    demos = np.stack([fixed_trajectory(pool["actions"][index]) for index in valid])
    demo_tensor = torch.tensor(demos, device=DEVICE)
    fold_records, fold_scores = [], []
    for heldout in range(4):
        model, record = train_fold(classifier_type, trajectories, labels, groups, heldout, 700 + heldout)
        with torch.inference_mode():
            scores = np.concatenate([model(batch).detach().cpu().numpy()
                                     for batch in demo_tensor.split(64)])
        fold_scores.append(scores); fold_records.append(record)
    scores = np.mean(fold_scores, axis=0)
    order = np.lexsort((valid, -scores))
    selected = valid[order[:KEEP]]
    np.savez_compressed(output, schema="placeyaw_demoscore_selection_v1",
                        selected=selected, valid=valid, scores=scores,
                        fold_scores=np.stack(fold_scores), fold_records_json=json.dumps(fold_records),
                        official_commit=EXPECTED_COMMIT,
                        official_models_sha256=EXPECTED_MODELS_SHA256, **expected)
    return {"selected": len(selected), "score_range": [float(scores.min()), float(scores.max())],
            "folds": fold_records, "demo_labels_read": False}


def train_policy(observations, actions, indices, seed):
    model, optimizer, x, y, mean, std = initialize_bc(observations, actions, indices, seed)
    for _ in range(300):
        permutation = torch.randperm(len(x), device=DEVICE)
        for start in range(0, len(x), 512):
            batch = permutation[start:start + 512]
            xb = (x[batch] - mean) / std + 0.2 * torch.randn_like(x[batch])
            optimizer.zero_grad(); ((model(xb) - y[batch]) ** 2).mean().backward(); optimizer.step()
    return model, mean, std


def evaluate(c01, selection, output, tag="full"):
    os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
    sys.path.insert(0, str(c01))
    import gymnasium as gym
    import placeyaw_pool  # noqa: F401
    selected_payload = np.load(selection)
    expected = frozen_hashes()
    for key, value in expected.items():
        if str(selected_payload[key]) != value:
            raise RuntimeError(f"selection artifact {key} mismatch")
    if str(selected_payload["schema"]) != "placeyaw_demoscore_selection_v1":
        raise RuntimeError("unexpected selection artifact schema")
    if str(selected_payload["official_commit"]) != EXPECTED_COMMIT:
        raise RuntimeError("selection official commit mismatch")
    if str(selected_payload["official_models_sha256"]) != EXPECTED_MODELS_SHA256:
        raise RuntimeError("selection official model hash mismatch")
    selected = selected_payload["selected"].astype(int)
    fold_records = json.loads(str(selected_payload["fold_records_json"]))
    pool = load_pool(c01, tag, include_labels=True)
    valid = np.where(pool["valid"])[0]
    if len(selected) != KEEP or len(np.unique(selected)) != KEEP or not np.isin(selected, valid).all():
        raise RuntimeError("selection must contain 130 unique valid demonstrations")
    env = gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state",
                   control_mode="pd_ee_delta_pose")
    rates = []
    for seed in POLICY_SEEDS:
        model, mean, std = train_policy(pool["observations"], pool["actions"], selected, seed)
        successes = 0
        model.eval()
        for episode in range(30):
            _, success = rollout(model, mean, std, env, seed * 10000 + episode)
            successes += success
        rates.append(successes / 30.0)
    env.close()
    payload = {"schema": "placeyaw_demoscore_official_v1", **expected,
               "official_commit": EXPECTED_COMMIT, "tag": tag, "k": KEEP,
               "official_models_sha256": EXPECTED_MODELS_SHA256,
               "online_rollouts": 200, "policy_seeds": list(POLICY_SEEDS),
               "n_eval": 30, "demoscore_all": rates,
               "demoscore_mean": float(np.mean(rates)),
               "online_successes": int(sum(item["heldout_successes"] for item in fold_records)),
               "online_failures": int(200 - sum(item["heldout_successes"] for item in fold_records)),
               "classifier_folds": fold_records,
               "selection_purity": float(np.mean(pool["corrupt"][selected] == 0)),
               "selected_indices": selected.tolist()}
    Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def analyze(evaluation, archive_first, archive_second, output):
    current = json.loads(Path(evaluation).read_text(encoding="utf-8"))
    if any(current.get(key) != value for key, value in frozen_hashes().items()):
        raise RuntimeError("evaluation hash mismatch")
    if current.get("schema") != "placeyaw_demoscore_official_v1":
        raise RuntimeError("unexpected evaluation schema")
    if (current.get("official_commit") != EXPECTED_COMMIT
            or current.get("official_models_sha256") != EXPECTED_MODELS_SHA256):
        raise RuntimeError("evaluation official source mismatch")
    if (current.get("policy_seeds") != list(POLICY_SEEDS) or current.get("n_eval") != 30
            or current.get("online_rollouts") != 200):
        raise RuntimeError("evaluation design does not match the frozen protocol")
    first = json.loads(Path(archive_first).read_text(encoding="utf-8"))
    second = json.loads(Path(archive_second).read_text(encoding="utf-8"))
    if first["seeds"] + second["seeds"] != list(POLICY_SEEDS):
        raise RuntimeError("archived GeoCheck seeds do not match")
    if len(first["cert_all"]) != len(first["seeds"]) or len(second["cert_all"]) != len(second["seeds"]):
        raise RuntimeError("archived GeoCheck rates do not match their seed lists")
    geocheck = np.asarray(first["cert_all"] + second["cert_all"], float)
    demoscore = np.asarray(current["demoscore_all"], float)
    if demoscore.shape != (len(POLICY_SEEDS),):
        raise RuntimeError("Demo-SCORE evaluation must contain all 16 seed rates")
    if (not np.isfinite(geocheck).all() or not np.isfinite(demoscore).all()
            or not ((0 <= geocheck) & (geocheck <= 1)).all()
            or not ((0 <= demoscore) & (demoscore <= 1)).all()):
        raise RuntimeError("policy rates must be finite probabilities")
    differences = geocheck - demoscore
    rng = np.random.RandomState(20260721)
    bootstrap = differences[rng.randint(0, len(differences), size=(100000, len(differences)))].mean(1)
    nonzero = differences[np.abs(differences) > 1e-12]
    positive = int(np.sum(nonzero > 0))
    sign_p = float(binomtest(positive, len(nonzero), 0.5, alternative="two-sided").pvalue) if len(nonzero) else 1.0
    interval = np.percentile(bootstrap, [2.5, 97.5]).astype(float).tolist()
    verdict = "geocheck_superiority" if interval[0] > 0 else "demoscore_superiority" if interval[1] < 0 else "parity"
    payload = {"schema": "placeyaw_demoscore_analysis_v1", **frozen_hashes(),
               "geocheck_all": geocheck.tolist(), "demoscore_all": demoscore.tolist(),
               "paired_difference": differences.tolist(),
               "geocheck_mean": float(geocheck.mean()), "demoscore_mean": float(demoscore.mean()),
               "delta_mean": float(differences.mean()), "delta_ci95": interval,
               "sign_test_p": sign_p, "nonzero_seed_count": int(len(nonzero)),
               "verdict": verdict, "online_rollouts": 200,
               "official_commit": EXPECTED_COMMIT,
               "official_models_sha256": EXPECTED_MODELS_SHA256,
               "online_successes": current["online_successes"],
               "online_failures": current["online_failures"],
               "classifier_folds": current["classifier_folds"],
               "selection_purity": current["selection_purity"]}
    Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="stage", required=True)
    collect_parser = sub.add_parser("collect"); collect_parser.add_argument("--c01", type=Path, required=True)
    collect_parser.add_argument("--output", type=Path, required=True); collect_parser.add_argument("--tag", default="full")
    select_parser = sub.add_parser("select"); select_parser.add_argument("--c01", type=Path, required=True)
    select_parser.add_argument("--online", type=Path, required=True); select_parser.add_argument("--official-repo", type=Path, required=True)
    select_parser.add_argument("--output", type=Path, required=True); select_parser.add_argument("--tag", default="full")
    eval_parser = sub.add_parser("evaluate"); eval_parser.add_argument("--c01", type=Path, required=True)
    eval_parser.add_argument("--selection", type=Path, required=True); eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.add_argument("--tag", default="full")
    analysis_parser = sub.add_parser("analyze"); analysis_parser.add_argument("--evaluation", type=Path, required=True)
    analysis_parser.add_argument("--archive-first", type=Path, required=True); analysis_parser.add_argument("--archive-second", type=Path, required=True)
    analysis_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "collect": result = collect(args.c01, args.output, args.tag)
    elif args.stage == "select": result = select(args.c01, args.online, args.official_repo, args.output, args.tag)
    elif args.stage == "evaluate": result = evaluate(args.c01, args.selection, args.output, args.tag)
    else: result = analyze(args.evaluation, args.archive_first, args.archive_second, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
