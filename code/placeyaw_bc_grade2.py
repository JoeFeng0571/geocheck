"""GRADE RERUN v2 (E3) -- decisive test of the random100 > oracle100 anomaly, arm set per GPT-5.6 round 2.
Frozen union normalization [R1], fixed 6000-update budget [R2], shared 60-episode eval panel [R3], 4 seeds.
NO cert arms -- this experiment is about the anomaly mechanism, not curation.

Arms:  label_clean60 | oracle100 (60 clean_succ + 40 corrupt_succ) | mix100 (60 clean_succ + 40 corrupt_FAIL)
       random100 x5 FIXED draws (all 5 x all seeds: subset variance separated from init variance) | all260
Prereg reads in W1_RESCUE_NOTES.md S13. succ carries a -1 sentinel: test ==1/==0, never .sum().
"""
import os, sys, json, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
import h5py, torch, torch.nn as nn, gymnasium as gym
import placeyaw_pool  # noqa
DEV = "cuda"; C01 = "/root/autodl-tmp/predrep/c01"; RNG = lambda s: np.random.RandomState(s)
N_PANEL = int(os.environ.get("PY_PANEL", 60)); PANEL0 = 900000
UPDATES = int(os.environ.get("PY_UPDATES", 6000))
NOISE = float(os.environ.get("PYBC_NOISE", 0.2))
SEEDS = [int(x) for x in os.environ.get("PY_SEEDS", "1,2,3,4").split(",")]
TAG = "grade"


class BC(nn.Module):
    def __init__(s, di, do):
        super().__init__(); s.n = nn.Sequential(nn.Linear(di, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, do))
    def forward(s, x): return s.n(x)


def load_ee(tag):
    f = h5py.File(f"{C01}/pyrec_{tag}/pyrec_{tag}.state.pd_ee_delta_pose.physx_cpu.h5", "r")
    ks = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
    ids = [int(k.split("_")[1]) for k in ks]
    O, A = [], []
    for k in ks:
        a = f[k]["actions"][:]; o = f[k]["obs"][:][:len(a)]
        O.append(o.astype(np.float32)); A.append(a.astype(np.float32))
    return O, A, np.array(ids)


def train_bc(O, A, idx, mu, sd, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(np.concatenate([O[i] for i in idx]), device=DEV)
    Y = torch.tensor(np.concatenate([A[i] for i in idx]), device=DEV)
    m = BC(X.shape[1], Y.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3)
    g = torch.Generator(device=DEV); g.manual_seed(seed * 7919 + 13)
    for u in range(UPDATES):
        bi = torch.randint(0, len(X), (512,), device=DEV, generator=g)
        xb = (X[bi] - mu) / sd
        if NOISE > 0: xb = xb + NOISE * torch.randn_like(xb)
        opt.zero_grad(); ((m(xb) - Y[bi]) ** 2).mean().backward(); opt.step()
    return m


def _obs_np(env):
    o = env.unwrapped.get_obs()
    if torch.is_tensor(o): o = o.detach().cpu().numpy()
    return np.asarray(o, dtype=np.float32).ravel()


@torch.no_grad()
def eval_panel(m, mu, sd, env):
    outs = np.zeros(N_PANEL, np.int8)
    for e in range(N_PANEL):
        env.reset(seed=PANEL0 + e)
        for t in range(200):
            o = torch.tensor(_obs_np(env), device=DEV)[None]
            a = m((o - mu) / sd)[0].cpu().numpy()
            _, _, term, trunc, _ = env.step(np.clip(a, -1, 1))
            if bool(term) or bool(trunc): break
        outs[e] = int(env.unwrapped.evaluate()["success"].item())
    return outs


def main():
    O, A, ids = load_ee(TAG)
    L = np.load(f"{C01}/placeyaw_labels_{TAG}.npz")
    corr, succ, planfail = L["corrupt"], L["succ"], L["planfail"]
    AU = np.load(f"{C01}/placeyaw_audit_{TAG}.npz"); h5succ = AU["h5succ"]
    assert (ids == np.arange(len(succ))).all(), "h5/label misalignment"
    assert len(h5succ) == len(succ), "audit/label length mismatch"
    valid = planfail == 0
    assert (h5succ[valid] >= 0).all(), "audit did not cover every valid trajectory"

    perm = RNG(0).permutation
    clean_ok = perm(np.where(valid & (corr == 0) & (succ == 1) & (h5succ == 1))[0])
    csucc = perm(np.where(valid & (corr == 1) & (succ == 1) & (h5succ == 1))[0])
    cfail = perm(np.where(valid & (corr == 1) & (succ == 0))[0])
    vidx = np.where(valid)[0]
    print(f"cells (conv-verified): clean_succ={len(clean_ok)} corrupt_succ={len(csucc)} corrupt_fail={len(cfail)}",
          flush=True)
    # conv-verification can shave the clean cell (grade: 60 -> 59, the one stale flip was a clean demo);
    # size the clean core adaptively and keep every composite arm at core+n_cs so sizes stay matched.
    n_core = min(60, len(clean_ok)); n_cs = min(40, len(csucc), len(cfail))
    assert n_core >= 55 and n_cs >= 35, f"cells too thin: core={n_core} cs={n_cs}"
    clean_core = clean_ok[:n_core]
    n_big = n_core + n_cs
    arms = {"label_clean60": clean_core,
            "oracle100": np.concatenate([clean_core, csucc[:n_cs]]),
            "mix100": np.concatenate([clean_core, cfail[:n_cs]]),   # same clean core, corrupt part OUTSIDE tol
            "all260": vidx}
    for j in range(5):
        arms[f"random100_{j}"] = vidx[RNG(101 + j).choice(len(vidx), n_big, replace=False)]  # FIXED across seeds
    def purity(ix): return float((succ[ix] == 1).mean())
    for a, ix in arms.items():
        nt = int(sum(len(A[i]) for i in ix))
        print(f"  arm {a:14s} n={len(ix):3d}  purity={purity(ix):.3f}  transitions={nt}", flush=True)

    obs_all = np.concatenate([O[i] for i in vidx])
    mu = torch.tensor(obs_all.mean(0, keepdims=True), device=DEV)
    sd = torch.tensor(obs_all.std(0, keepdims=True) + 1e-6, device=DEV)

    env = gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state", control_mode="pd_ee_delta_pose")
    res = {a: [] for a in arms}; episodes = {a: [] for a in arms}
    for s in SEEDS:
        for a, ix in arms.items():
            m = train_bc(O, A, ix, mu, sd, seed=s)
            ep = eval_panel(m, mu, sd, env)
            episodes[a].append(ep); res[a].append(float(ep.mean()))
        print(f"seed {s}: " + " ".join(f"{a}={res[a][-1]:.3f}" for a in arms), flush=True)
    env.close()

    out = {"n_panel": N_PANEL, "updates": UPDATES, "noise": NOISE, "seeds": SEEDS, "frozen_norm": True,
           "n_corrupt_succ_used": int(n_cs),
           "arm_purity": {a: purity(ix) for a, ix in arms.items()}}
    for a in arms:
        v = np.array(res[a]); out[a + "_mean"] = float(v.mean()); out[a + "_std"] = float(v.std()); out[a + "_all"] = v.tolist()
    rnd = np.array([res[f"random100_{j}"] for j in range(5)])      # (5 subsets, n_seeds)
    out["random100_subset_means"] = rnd.mean(1).tolist()           # per-subset mean over seeds
    out["random100_grand_mean"] = float(rnd.mean()); out["random100_between_subset_std"] = float(rnd.mean(1).std())
    for nm, x, yv in [("A_oracle_vs_randmean", "oracle100", rnd.mean(0)),
                      ("C_mix_vs_oracle", "mix100", np.array(res["oracle100"])),
                      ("size_oracle_vs_clean60", "oracle100", np.array(res["label_clean60"]))]:
        d = np.array(res[x]) - np.asarray(yv)
        out[nm] = dict(mean=float(d.mean()), std=float(d.std()), n_pos=int((d > 0).sum()), n_tie=int((d == 0).sum()))
    np.savez(f"{C01}/placeyaw_bc_grade2_episodes.npz", **{a: np.array(episodes[a]) for a in arms})
    json.dump(out, open(f"{C01}/placeyaw_bc_grade2.json", "w"), indent=2)
    print("\n=== GRADE RERUN v2 (frozen norm, fixed updates, shared panel) ===")
    for a in arms:
        print(f"  {a:14s} {out[a+'_mean']:.3f}+-{out[a+'_std']:.3f}")
    print(f"  random100 per-subset means {np.round(rnd.mean(1), 3).tolist()}  between-subset std {out['random100_between_subset_std']:.3f}")
    print(f"  (a) oracle - mean(random x5) = {out['A_oracle_vs_randmean']['mean']:+.3f} "
          f"(>=0 => anomaly was the normalization artifact)")
    print(f"  (c) mix100 - oracle100       = {out['C_mix_vs_oracle']['mean']:+.3f} "
          f"(>0 => outside-tolerance corrupt trajectories help beyond the clean core)")
    print(f"  size: oracle100 - clean60    = {out['size_oracle_vs_clean60']['mean']:+.3f}")
    print("__GRADE2_DONE__", flush=True)


if __name__ == "__main__":
    main()
