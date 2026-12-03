"""S4: the W1-closing downstream RESCUE. Curate the place-at-yaw demo pool by the certificate vs the
centroid-to-goal baseline vs controls, train BC on each kept set, evaluate downstream task success in
ManiSkill. Mirrors the flagship paired protocol (geocheck_stack_8seed_detv2.py) exactly; only the task
(rotation, not translation), the curator score source, and the eval env change.

Arms (all keep the SAME count k = #clean demos, for fairness):
  cert   : keep the k LOWEST cert_num (dense held-out goal-residual; RANK not rho=1 threshold, per
           placeyaw_dose Finding 2). Should keep mostly clean demos.
  cent   : keep the k LOWEST || achieved_xy - goal_xy || (centroid-to-goal, GT positions = STRONGEST
           form of the baseline). Blind to yaw -> keeps a clean/corrupt MIX.  <-- the opponent, RUN not conceded
  all    : keep all 220 (no curation).
  random : keep a random k.
  clean  : keep the clean & succeeded demos (oracle upper bound).

PRE-REGISTERED (before any BC number is seen):
  EXPECTED  cert ~= clean  >>  cent ~= all ~= random  , cert beats cent every seed.
  NULL/against-us  cert ~= cent  ->  the certificate's yaw resolution does not convert to a downstream
                   curation gain; report as-is (the honest negative that W1 asked to be tested).

SANITY GATE (env PYBC_SANITY=1): train+eval ONLY the clean arm on 1 seed and stop, to confirm BC on this
task converges to non-trivial success BEFORE spending the 6-arm x 8-seed sweep (single 4090D).
"""
import os, sys, json, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
import torch, torch.nn as nn, gymnasium as gym
import placeyaw_pool  # noqa  (registers PlaceYawPool-v0, defines the env with goal_enc obs + yaw success)

DEV = "cuda"; C01 = "/root/autodl-tmp/predrep/c01"; RNG = lambda s: np.random.RandomState(s)
N_EVAL = 30; EPOCHS = 300; SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]


class BC(nn.Module):
    def __init__(s, di, do):
        super().__init__(); s.n = nn.Sequential(nn.Linear(di, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, do))
    def forward(s, x): return s.n(x)


NOISE = float(os.environ.get("PYBC_NOISE", 0.0))     # DART-style obs-noise augmentation (normalized units)


def train_bc(O, A, idx, seed=0, noise=None):
    noise = NOISE if noise is None else noise
    torch.manual_seed(seed)
    X = torch.tensor(np.concatenate([O[i] for i in idx]), dtype=torch.float32, device=DEV)
    Y = torch.tensor(np.concatenate([A[i] for i in idx]), dtype=torch.float32, device=DEV)
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6
    m = BC(X.shape[1], Y.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(EPOCHS):
        p = torch.randperm(len(X), device=DEV)
        for b in range(0, len(X), 512):
            bi = p[b:b + 512]; xb = (X[bi] - mu) / sd
            if noise > 0: xb = xb + noise * torch.randn_like(xb)   # teaches a corrective policy robust to drift
            opt.zero_grad(); (((m(xb) - Y[bi]) ** 2).mean()).backward(); opt.step()
    return m, mu, sd


def _obs_np(env):
    o = env.unwrapped.get_obs()                            # EXACT same call the pool used to record obs
    if torch.is_tensor(o): o = o.detach().cpu().numpy()
    return np.asarray(o, dtype=np.float32).ravel()


@torch.no_grad()
def eval_bc(m, mu, sd, n_eval, seed, env):
    succ = 0
    for e in range(n_eval):
        env.reset(seed=seed * 10000 + e)                   # paired: same seeds across arms for a given seed s
        for t in range(200):
            o = torch.tensor(_obs_np(env), device=DEV)[None]     # obs BEFORE the action (matches training pairs)
            a = m((o - mu) / sd)[0].cpu().numpy()
            _, _, term, trunc, _ = env.step(a)                   # pd_joint_pos = RAW joint radians (NOT [-1,1]); no clip
            if bool(term) or bool(trunc): break
        succ += int(env.unwrapped.evaluate()["success"].item())
    return succ / n_eval


def main():
    D = np.load(C01 + "/" + os.environ.get("PY_POOL", "placeyaw_pool.npz"), allow_pickle=True)
    O = D["O"]; A = D["A"]; succ = D["succ"].astype(bool); corr = D["corrupt"].astype(bool)
    n = len(O)
    k = int((corr == 0).sum())                              # keep budget = # clean demos
    clean_idx = np.where((corr == 0) & succ)[0]
    def purity(idx): return float((~corr[idx]).mean()) if len(idx) else float("nan")

    env = gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state", control_mode="pd_joint_pos")

    if os.environ.get("PYBC_SANITY") == "1":                # only needs the pool -> can run before S3 finishes
        sweep = [float(x) for x in os.environ.get("PYBC_SWEEP", "0.0,0.1,0.2,0.4").split(",")]
        for nz in sweep:
            m, mu, sd = train_bc(O, A, clean_idx, seed=1, noise=nz)
            grasp = pos_ok = yaw_ok = succ_ct = 0
            with torch.no_grad():
                for e in range(N_EVAL):
                    env.reset(seed=10000 + e); grasped_ever = 0
                    for t in range(200):
                        o = torch.tensor(_obs_np(env), device=DEV)[None]
                        a = m((o - mu) / sd)[0].cpu().numpy()
                        _, _, term, trunc, _ = env.step(a)       # raw joint radians; NO [-1,1] clip
                        grasped_ever = max(grasped_ever, int(env.unwrapped.agent.is_grasping(env.unwrapped.cube).item()))
                        if bool(term) or bool(trunc): break
                    ev = env.unwrapped.evaluate()
                    grasp += grasped_ever; pos_ok += int(ev["pos_err"] <= 0.04)
                    yaw_ok += int(ev["yaw_err"] <= 0.26); succ_ct += int(ev["success"].item())
            print(f"[SANITY noise={nz}] clean-arm (n={len(clean_idx)}), {N_EVAL} eps -> "
                  f"success {succ_ct/N_EVAL:.3f} | grasp {grasp/N_EVAL:.2f} pos_ok {pos_ok/N_EVAL:.2f} "
                  f"yaw_ok {yaw_ok/N_EVAL:.2f}", flush=True)
        print("__BC_SANITY_DONE__", flush=True); env.close(); return

    # --- full sweep needs the certificate scores ---
    C = np.load(C01 + "/placeyaw_cert.npz")
    cert = C["cert_num"]; ok = C["ok"]
    # centroid-to-goal computed DIRECTLY from the pool (GT positions), independent of the cert's abstain
    # -> the strongest, decoupled form of the opponent (run it, don't concede via cert's nan).
    p1 = D["p1"]; goal = D["goal"]
    cent = np.linalg.norm(p1[:, :2, 3] - goal[:, :2], axis=1)
    print(f"n={n} demos  clean={int((corr==0).sum())} (succ {succ[corr==0].mean():.2f})  "
          f"corrupt={int((corr==1).sum())}  cert_ok={int(ok.sum())}  keep k={k}", flush=True)
    # curated index sets (ranked, not thresholded)
    cert_rank = np.where(ok)[0][np.argsort(cert[ok])][:k]           # lowest-cert k among cert-scored demos
    cent_rank = np.argsort(cent)[:k]                                # lowest centroid-to-goal k (all demos scored)
    ARMS = ["cert", "cent", "all", "random", "clean"]
    print("kept-set purity (frac clean):  " + "  ".join(
        f"{a}={purity(idx):.2f}" for a, idx in [("cert", cert_rank), ("cent", cent_rank),
                                                ("all", np.arange(n)), ("clean", clean_idx)]), flush=True)
    res = {a: [] for a in ARMS}
    for s in SEEDS:
        runs = {"cert": cert_rank, "cent": cent_rank, "all": np.arange(n),
                "random": RNG(s + 2).choice(n, k, replace=False), "clean": clean_idx}
        for a in ARMS:
            m, mu, sd = train_bc(O, A, runs[a], seed=s)
            res[a].append(eval_bc(m, mu, sd, N_EVAL, s, env))
        print(f"seed {s}: " + " ".join(f"{a}={res[a][-1]:.3f}" for a in ARMS), flush=True)
    env.close()

    out = {"n": n, "k": k, "n_eval": N_EVAL, "seeds": SEEDS, "paired": True,
           "purity_cert": purity(cert_rank), "purity_cent": purity(cent_rank),
           "kept_cert": cert_rank.tolist(), "kept_cent": cent_rank.tolist()}
    for a in ARMS:
        v = np.array(res[a]); out[a + "_mean"] = float(v.mean()); out[a + "_std"] = float(v.std()); out[a + "_all"] = v.tolist()
    for x, y in [("cert", "cent"), ("cert", "all"), ("cert", "random")]:
        d = np.array(res[x]) - np.array(res[y])
        out[f"{x}_minus_{y}"] = [float(d.mean()), float(d.std())]
        out[f"{x}_beats_{y}_every_seed"] = bool((d > 0).all())
    json.dump(out, open(C01 + "/placeyaw_bc.json", "w"), indent=2)
    print("\n=== PLACE-AT-YAW downstream rescue (8 seeds, paired) ===")
    print("  " + " | ".join(f"{a} {out[a+'_mean']:.3f}±{out[a+'_std']:.3f}" for a in ARMS))
    print(f"  cert-cent {out['cert_minus_cent'][0]:+.3f} (beats every seed: {out['cert_beats_cent_every_seed']}) | "
          f"cert-all {out['cert_minus_all'][0]:+.3f}")
    print("__BC_DONE__", flush=True)


if __name__ == "__main__":
    main()
