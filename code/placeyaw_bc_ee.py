"""Stage-3 of Option B: BC on pd_ee_delta_pose actions (converted from the MP demos). ee-delta control is
normalized to [-1,1] and applies small end-effector increments through the controller's IK, which is far
more robust to the covariate shift that killed absolute-joint BC (placeyaw_diag: obs drift 0.18 from GPU
contact non-determinism). SANITY first: clean-arm grasp+success. If grasp recovers, ee-delta is the fix.

Loads the converted trajectory h5 (obs [T+1,46], actions [T,7]) + placeyaw_labels_<tag>.npz (corrupt,
succ, planfail per episode, aligned by order). Eval uses control_mode=pd_ee_delta_pose, actions clipped
to [-1,1] (they ARE normalized in this mode -- unlike raw joint radians).
"""
import os, sys, json, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
import h5py, torch, torch.nn as nn, gymnasium as gym
import placeyaw_pool  # noqa  registers PlaceYawPool-v0
DEV = "cuda"; C01 = "/root/autodl-tmp/predrep/c01"; RNG = lambda s: np.random.RandomState(s)
N_EVAL = 30; EPOCHS = int(os.environ.get("PY_EPOCHS", 300)); NOISE = float(os.environ.get("PYBC_NOISE", 0.0))
TAG = os.environ.get("PY_TAG", "test")


class BC(nn.Module):
    def __init__(s, di, do):
        super().__init__(); s.n = nn.Sequential(nn.Linear(di, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, do))
    def forward(s, x): return s.n(x)


def load_ee(tag):
    f = h5py.File(f"{C01}/pyrec_{tag}/pyrec_{tag}.state.pd_ee_delta_pose.physx_cpu.h5", "r")
    ks = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
    O, A = [], []
    for k in ks:
        a = f[k]["actions"][:]; o = f[k]["obs"][:][:len(a)]   # obs[t] pairs with action[t]
        O.append(o.astype(np.float32)); A.append(a.astype(np.float32))
    L = np.load(f"{C01}/placeyaw_labels_{tag}.npz")
    return O, A, L["corrupt"], L["succ"], L["planfail"]


def train_bc(O, A, idx, seed=0, noise=None):
    noise = NOISE if noise is None else noise
    torch.manual_seed(seed)
    X = torch.tensor(np.concatenate([O[i] for i in idx]), device=DEV)
    Y = torch.tensor(np.concatenate([A[i] for i in idx]), device=DEV)
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6
    m = BC(X.shape[1], Y.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(EPOCHS):
        p = torch.randperm(len(X), device=DEV)
        for b in range(0, len(X), 512):
            bi = p[b:b + 512]; xb = (X[bi] - mu) / sd
            if noise > 0: xb = xb + noise * torch.randn_like(xb)
            opt.zero_grad(); ((m(xb) - Y[bi]) ** 2).mean().backward(); opt.step()
    return m, mu, sd


def _obs_np(env):
    o = env.unwrapped.get_obs()
    if torch.is_tensor(o): o = o.detach().cpu().numpy()
    return np.asarray(o, dtype=np.float32).ravel()


@torch.no_grad()
def eval_bc(m, mu, sd, env, seed, diag=False):
    s = g = pO = yO = 0
    for e in range(N_EVAL):
        env.reset(seed=seed * 10000 + e); grasped = 0
        for t in range(200):
            o = torch.tensor(_obs_np(env), device=DEV)[None]
            a = m((o - mu) / sd)[0].cpu().numpy()
            _, _, term, trunc, _ = env.step(np.clip(a, -1, 1))     # ee-delta IS normalized to [-1,1]
            grasped = max(grasped, int(env.unwrapped.agent.is_grasping(env.unwrapped.cube).item()))
            if bool(term) or bool(trunc): break
        ev = env.unwrapped.evaluate()
        s += int(ev["success"].item()); g += grasped
        pO += int(ev["pos_err"] <= 0.04); yO += int(ev["yaw_err"] <= 0.26)
    return (s / N_EVAL, g / N_EVAL, pO / N_EVAL, yO / N_EVAL) if diag else s / N_EVAL


def main():
    O, A, corr, succ, planfail = load_ee(TAG)
    ok = planfail == 0
    clean_idx = np.where(ok & (corr == 0) & (succ == 1))[0]
    print(f"tag={TAG} trajs={len(O)}  clean_ok={len(clean_idx)}  obs_dim={O[0].shape[1]} act_dim={A[0].shape[1]}", flush=True)
    env = gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state", control_mode="pd_ee_delta_pose")

    if os.environ.get("PYEE_SANITY") == "1":
        for nz in [float(x) for x in os.environ.get("PYBC_SWEEP", "0.0,0.1").split(",")]:
            m, mu, sd = train_bc(O, A, clean_idx, seed=1, noise=nz)
            s, g, po, yo = eval_bc(m, mu, sd, env, 1, diag=True)
            print(f"[EE-SANITY noise={nz}] clean-arm (n={len(clean_idx)}) -> success {s:.3f} | grasp {g:.2f} "
                  f"pos_ok {po:.2f} yaw_ok {yo:.2f}", flush=True)
        print("__EE_SANITY_DONE__", flush=True); env.close(); return

    # --- full paired sweep: cert vs centroid-to-goal vs all vs random vs clean ---
    C = np.load(f"{C01}/placeyaw_cert_{TAG}.npz"); cert = C["cert_num"]; okc = C["ok"]
    L = np.load(f"{C01}/placeyaw_labels_{TAG}.npz"); p1 = L["p1"]; goal = L["goal"]
    cent = np.linalg.norm(p1[:, :2, 3] - goal[:, :2], axis=1)     # centroid-to-goal (GT, decoupled from cert)
    valid = ok                                                    # planfail == 0
    k = int((valid & (corr == 0)).sum())                          # keep budget = # valid clean demos
    def purity(idx): return float((~corr[idx].astype(bool)).mean()) if len(idx) else float("nan")
    cert_ok = okc & valid
    cert_rank = np.where(cert_ok)[0][np.argsort(cert[cert_ok])][:k]
    vidx = np.where(valid)[0]
    cent_rank = vidx[np.argsort(cent[vidx])][:k]
    all_idx = vidx
    # 8 seeds gave cert-cent +0.250 at 7/8 (one-sided sign p=0.07). Reviewer asked for more seeds to
    # firm the downstream claim; PY_SEEDS=1..16 doubles it. The arms, pool, k and eval protocol are
    # UNCHANGED -- this only adds seeds, so the 8-seed result stays a prefix of the 16-seed one.
    SEEDS = [int(x) for x in os.environ.get("PY_SEEDS", "1,2,3,4,5,6,7,8").split(",")]
    ARMS = ["cert", "cent", "all", "random", "clean"]
    print(f"k={k}  purity cert={purity(cert_rank):.2f} cent={purity(cent_rank):.2f} clean={purity(clean_idx):.2f}", flush=True)
    res = {a: [] for a in ARMS}
    for s in SEEDS:
        runs = {"cert": cert_rank, "cent": cent_rank, "all": all_idx,
                "random": vidx[RNG(s + 2).choice(len(vidx), k, replace=False)], "clean": clean_idx}
        for a in ARMS:
            m, mu, sd = train_bc(O, A, runs[a], seed=s)
            res[a].append(eval_bc(m, mu, sd, env, s))
        print(f"seed {s}: " + " ".join(f"{a}={res[a][-1]:.3f}" for a in ARMS), flush=True)
    env.close()
    out = {"tag": TAG, "n": len(O), "k": k, "n_eval": N_EVAL, "noise": NOISE, "seeds": SEEDS, "paired": True,
           "purity_cert": purity(cert_rank), "purity_cent": purity(cent_rank)}
    for a in ARMS:
        v = np.array(res[a]); out[a + "_mean"] = float(v.mean()); out[a + "_std"] = float(v.std()); out[a + "_all"] = v.tolist()
    for x, y in [("cert", "cent"), ("cert", "all"), ("cert", "random")]:
        d = np.array(res[x]) - np.array(res[y])
        out[f"{x}_minus_{y}"] = [float(d.mean()), float(d.std())]; out[f"{x}_beats_{y}_every_seed"] = bool((d > 0).all())
    # never clobber the archived 8-seed result: the 16-seed run writes its own file
    json.dump(out, open(f"{C01}/{os.environ.get('PY_OUT', f'placeyaw_bc_ee_{TAG}.json')}", "w"), indent=2)
    print("\n=== PLACE-AT-YAW ee-delta rescue (8 seeds, paired) ===")
    print("  " + " | ".join(f"{a} {out[a+'_mean']:.3f}±{out[a+'_std']:.3f}" for a in ARMS))
    print(f"  cert-cent {out['cert_minus_cent'][0]:+.3f} (every seed {out['cert_beats_cent_every_seed']}) | "
          f"cert-all {out['cert_minus_all'][0]:+.3f}")
    print("__EE_BC_DONE__", flush=True)


if __name__ == "__main__":
    main()
