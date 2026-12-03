"""S4 (action-chunking): the W1-closing downstream rescue with a receding-horizon action-chunking policy,
the standard fix for the covariate-shift failure of memoryless BC on MP demos (diagnosed in
placeyaw_diag.py: BC fits the map perfectly, MSE 9e-5, but drifts because GPU contact physics is
non-deterministic and absolute pd_joint_pos control cannot recover step-by-step).

Policy: obs_t -> the next K actions (chunk). Execution: predict a chunk, run its first KEXEC actions
open-loop, then RE-OBSERVE and re-predict (receding horizon). This cuts policy decisions ~KEXEC-fold, so
compounding error shrinks, while re-querying every KEXEC steps still closes the loop for correction.
Open-loop replay already GRASPS (placeyaw_diag), so a chunked policy should grasp too, then correct.

Curation arms are unchanged from placeyaw_bc.py (cert vs centroid-to-goal vs all vs random vs clean,
same keep budget k, 8 paired seeds). Certificate = ranked dense held-out goal-residual (placeyaw_cert).
SANITY gate (PYACT_SANITY=1): train+eval ONLY clean arm, sweeping KEXEC, to confirm grasp+success recover
BEFORE the 5-arm x 8-seed sweep.
"""
import os, sys, json, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
import torch, torch.nn as nn, gymnasium as gym
import placeyaw_pool  # noqa  registers PlaceYawPool-v0

DEV = "cuda"; C01 = "/root/autodl-tmp/predrep/c01"; RNG = lambda s: np.random.RandomState(s)
N_EVAL = 30; EPOCHS = int(os.environ.get("PY_EPOCHS", 400)); SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
K = int(os.environ.get("PY_K", 16))                      # chunk length predicted
KEXEC = int(os.environ.get("PY_KEXEC", 8))               # actions executed open-loop before re-observing
NOISE = float(os.environ.get("PYBC_NOISE", 0.1))


class ChunkBC(nn.Module):
    def __init__(s, di, do, Kc):
        super().__init__(); s.K = Kc; s.do = do
        s.n = nn.Sequential(nn.Linear(di, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, Kc * do))
    def forward(s, x): return s.n(x).reshape(-1, s.K, s.do)


def _obs_np(env):
    o = env.unwrapped.get_obs()
    if torch.is_tensor(o): o = o.detach().cpu().numpy()
    return np.asarray(o, dtype=np.float32).ravel()


def build_chunks(O, A, idx):
    """(obs_t) -> (actions[t:t+K]); pad the tail by repeating the last action."""
    Xs, Ys = [], []
    for i in idx:
        o, a = O[i], A[i]; T = len(a)
        for t in range(T):
            Xs.append(o[t]); ch = a[t:t + K]
            if len(ch) < K: ch = np.concatenate([ch, np.repeat(a[-1:], K - len(ch), axis=0)], 0)
            Ys.append(ch)
    return np.asarray(Xs, np.float32), np.asarray(Ys, np.float32)


def train_act(O, A, idx, seed=0, noise=None):
    noise = NOISE if noise is None else noise
    torch.manual_seed(seed)
    Xn, Yn = build_chunks(O, A, idx)
    X = torch.tensor(Xn, device=DEV); Y = torch.tensor(Yn, device=DEV)
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6
    m = ChunkBC(X.shape[1], Y.shape[2], K).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(EPOCHS):
        p = torch.randperm(len(X), device=DEV)
        for b in range(0, len(X), 512):
            bi = p[b:b + 512]; xb = (X[bi] - mu) / sd
            if noise > 0: xb = xb + noise * torch.randn_like(xb)
            opt.zero_grad(); ((m(xb) - Y[bi]) ** 2).mean().backward(); opt.step()
    return m, mu, sd


@torch.no_grad()
def rollout(m, mu, sd, env, seed, kexec=None):
    kexec = KEXEC if kexec is None else kexec
    env.reset(seed=seed); grasped = 0; t = 0; done = False
    while t < 200 and not done:
        o = torch.tensor(_obs_np(env), device=DEV)[None]
        chunk = m((o - mu) / sd)[0].cpu().numpy()               # [K, do]
        for k in range(min(kexec, K)):
            if t >= 200: break
            _, _, term, trunc, _ = env.step(chunk[k]); t += 1
            grasped = max(grasped, int(env.unwrapped.agent.is_grasping(env.unwrapped.cube).item()))
            if bool(term) or bool(trunc): done = True; break
    ev = env.unwrapped.evaluate()
    return dict(succ=int(ev["success"].item()), pos=float(ev["pos_err"]), yaw=float(ev["yaw_err"]), grasp=grasped)


def eval_arm(m, mu, sd, env, seed, kexec=None):
    s = g = 0
    for e in range(N_EVAL):
        r = rollout(m, mu, sd, env, seed * 10000 + e, kexec)
        s += r["succ"]; g += r["grasp"]
    return s / N_EVAL, g / N_EVAL


def main():
    D = np.load(C01 + "/" + os.environ.get("PY_POOL", "placeyaw_pool.npz"), allow_pickle=True)
    O = D["O"]; A = D["A"]; succ = D["succ"].astype(bool); corr = D["corrupt"].astype(bool); n = len(O)
    k = int((corr == 0).sum()); clean_idx = np.where((corr == 0) & succ)[0]
    def purity(idx): return float((~corr[idx]).mean()) if len(idx) else float("nan")
    env = gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state", control_mode="pd_joint_pos")

    if os.environ.get("PYACT_SANITY") == "1":
        m, mu, sd = train_act(O, A, clean_idx, seed=1)          # train ONCE (training is kexec-independent)
        for kx in [int(x) for x in os.environ.get("PY_KEXSWEEP", "16,8,4").split(",")]:
            s, g = eval_arm(m, mu, sd, env, 1, kexec=kx)
            print(f"[SANITY K={K} kexec={kx} noise={NOISE}] clean-arm (n={len(clean_idx)}) -> "
                  f"success {s:.3f}  grasp {g:.2f}", flush=True)
        print("__ACT_SANITY_DONE__", flush=True); env.close(); return

    C = np.load(C01 + "/placeyaw_cert.npz"); cert = C["cert_num"]; ok = C["ok"]
    p1 = D["p1"]; goal = D["goal"]; cent = np.linalg.norm(p1[:, :2, 3] - goal[:, :2], axis=1)
    cert_rank = np.where(ok)[0][np.argsort(cert[ok])][:k]
    cent_rank = np.argsort(cent)[:k]
    ARMS = ["cert", "cent", "all", "random", "clean"]
    print(f"n={n} k={k}  purity cert={purity(cert_rank):.2f} cent={purity(cent_rank):.2f} clean={purity(clean_idx):.2f}", flush=True)
    res = {a: [] for a in ARMS}
    for s in SEEDS:
        runs = {"cert": cert_rank, "cent": cent_rank, "all": np.arange(n),
                "random": RNG(s + 2).choice(n, k, replace=False), "clean": clean_idx}
        for a in ARMS:
            m, mu, sd = train_act(O, A, runs[a], seed=s)
            sr, _ = eval_arm(m, mu, sd, env, s)
            res[a].append(sr)
        print(f"seed {s}: " + " ".join(f"{a}={res[a][-1]:.3f}" for a in ARMS), flush=True)
    env.close()
    out = {"n": n, "k": k, "K": K, "KEXEC": KEXEC, "n_eval": N_EVAL, "seeds": SEEDS, "paired": True,
           "purity_cert": purity(cert_rank), "purity_cent": purity(cent_rank)}
    for a in ARMS:
        v = np.array(res[a]); out[a + "_mean"] = float(v.mean()); out[a + "_std"] = float(v.std()); out[a + "_all"] = v.tolist()
    for x, y in [("cert", "cent"), ("cert", "all"), ("cert", "random")]:
        d = np.array(res[x]) - np.array(res[y])
        out[f"{x}_minus_{y}"] = [float(d.mean()), float(d.std())]; out[f"{x}_beats_{y}_every_seed"] = bool((d > 0).all())
    json.dump(out, open(C01 + "/placeyaw_act.json", "w"), indent=2)
    print("\n=== PLACE-AT-YAW rescue, action-chunking (8 seeds, paired) ===")
    print("  " + " | ".join(f"{a} {out[a+'_mean']:.3f}±{out[a+'_std']:.3f}" for a in ARMS))
    print(f"  cert-cent {out['cert_minus_cent'][0]:+.3f} (every seed: {out['cert_beats_cent_every_seed']}) | "
          f"cert-all {out['cert_minus_all'][0]:+.3f}")
    print("__ACT_DONE__", flush=True)


if __name__ == "__main__":
    main()
