"""BIAS EXPERIMENT v2 -- curation value vs corruption bias. v1 was rewritten after a GPT-5.6 adversarial
design review (thread 019f6b03); every change below is tagged with the review item it answers.

QUESTION: zero-mean corruption (random +-Delta) partially self-averages in an L2 BC; systematic corruption
(one sign) shifts the conditional mean. Does no-curation collapse under bias, and does curation restore it?

v2 FIXES (vs v1):
  [R1] FROZEN normalization: one mu/sd from the union of all valid demos, shared by every arm; DART noise
       is added in that frozen space so its RAW magnitude is identical across arms. (v1: per-arm mu/sd made
       noise scale with arm support width -- GPT's top-ranked explanation for the grade random100 anomaly.)
  [R2] FIXED optimizer budget: every arm trains for the same number of minibatch updates, not epochs.
       (v1: 130-demo arms got ~2x the updates of 65-demo arms.)
  [R3] SHARED EVAL PANEL: all arms x all train seeds evaluate on the same fixed 60 episodes
       (reset seeds 900000..900059); per-episode outcomes saved for McNemar. (v1: eval panel coupled to
       train seed, 30 episodes, aggregate-only storage.)
  [R4] Full control grid: cert / cent / random65 curators on BOTH pools. random65 is REDRAWN per train seed.
       (v1: no cent65_unbiased, no random65 anywhere, random was one frozen lottery ticket.)
  [R5] Subsets drawn via RNG permutation, not recording-order prefixes; signed-mean dose of the 'unbiased'
       corrupt set asserted <= 10 deg and dose quartiles of both corrupt sets printed (exchangeability).
       (v1: prefixes + only |dose| means.)
  [R6] cert-arm membership overlap with clean65 printed BEFORE training. If cert65 == clean65 exactly in
       both pools, P3 degenerates to P1 (algebra, GPT item C) and is reported as CURATION value, not
       cert-specific value.
  [R7] Labels cross-checked against the conversion audit (placeyaw_audit_full.npz): demos whose converted
       outcome flipped are EXCLUDED from clean65/oracle construction (5/260 in the full pool).
QUANTITATIVE PREREG (S9v2 in W1_RESCUE_NOTES.md): P1 unbiased130-biased130 >= +0.10 & >=6/8 seeds;
P2a cert65_biased-biased130 >= +0.10 & >=6/8; P2b cert65_biased-cent65_biased >= +0.10 & >=6/8;
P3 [cert65_b - all_b] - [cert65_u - all_u] >= +0.10 & >=6/8. No equivalence claims; CIs only.
"""
import os, sys, json, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
import h5py, torch, torch.nn as nn, gymnasium as gym
import placeyaw_pool  # noqa  registers PlaceYawPool-v0
DEV = "cuda"; C01 = "/root/autodl-tmp/predrep/c01"; RNG = lambda s: np.random.RandomState(s)
N_PANEL = int(os.environ.get("PY_PANEL", 60)); PANEL0 = 900000
UPDATES = int(os.environ.get("PY_UPDATES", 6000))          # [R2] fixed minibatch-update budget per arm
NOISE = float(os.environ.get("PYBC_NOISE", 0.2))           # 0.2 REQUIRED (0.0 collapses every arm to ~0.03)
SEEDS = [int(x) for x in os.environ.get("PY_SEEDS", "1,2,3,4,5,6,7,8").split(",")]
TAG = "full"; NC = 65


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
    """[R1] frozen mu/sd passed in; [R2] fixed UPDATES minibatches regardless of arm size."""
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
    """[R3] fixed shared panel; returns per-episode binary outcomes."""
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
    corr, succ, planfail = L["corrupt"], L["succ"], L["planfail"]   # succ: -1 sentinel -> test ==1/==0
    p1, goal = L["p1"], L["goal"]
    C = np.load(f"{C01}/placeyaw_cert_{TAG}.npz"); cert = C["cert_num"]; okc = C["ok"]
    AU = np.load(f"{C01}/placeyaw_audit_{TAG}.npz"); h5succ = AU["h5succ"]   # [R7] converted outcome
    assert (ids == np.arange(len(succ))).all(), "h5/label misalignment"
    valid = planfail == 0
    conv_ok = valid & (h5succ >= 0)
    stale = valid & (succ == 1) & (h5succ == 0)
    print(f"[R7] stale labels excluded from clean pool: {int(stale.sum())}", flush=True)

    yaw1 = np.arctan2(p1[:, 1, 0], p1[:, 0, 0])
    serr = np.arctan2(np.sin(yaw1 - goal[:, 2]), np.cos(yaw1 - goal[:, 2]))
    perm = RNG(0).permutation                                     # [R5]
    cpos = perm(np.where(valid & (corr == 1) & (serr > 0))[0])
    cneg = perm(np.where(valid & (corr == 1) & (serr < 0))[0])
    clean_all = perm(np.where(valid & (corr == 0) & (succ == 1) & (h5succ == 1))[0])
    print(f"corrupt sign split: +{len(cpos)} / -{len(cneg)}   clean(conv-verified)={len(clean_all)}", flush=True)
    n_half = NC // 2
    assert max(len(cpos), len(cneg)) >= NC and min(len(cpos), len(cneg)) >= n_half + 1 and len(clean_all) >= NC
    clean65 = clean_all[:NC]
    big = cpos if len(cpos) >= len(cneg) else cneg
    unb_corr = np.concatenate([cpos[:n_half + 1], cneg[:n_half]])
    bia_corr = big[:NC]
    signed_mean = float(np.rad2deg(serr[unb_corr].mean()))
    q = lambda x: np.round(np.rad2deg(np.percentile(np.abs(serr[x]), [25, 50, 75])), 1)
    print(f"[R5] unbiased signed-mean dose {signed_mean:+.1f}deg (|assert|<=10) | "
          f"|dose| quartiles unb {q(unb_corr)} vs bia {q(bia_corr)}", flush=True)
    assert abs(signed_mean) <= 10, "unbiased corrupt set is not sign-balanced"
    pool_u = np.concatenate([clean65, unb_corr]); pool_b = np.concatenate([clean65, bia_corr])

    cent = np.linalg.norm(p1[:, :2, 3] - goal[:, :2], axis=1)
    def top_by(score, pool, k, need_ok=False):
        m = np.isin(np.arange(len(succ)), pool)
        if need_ok: m &= okc
        cand = np.where(m)[0]
        sel = cand[np.argsort(score[cand])][:k]
        assert len(sel) == k and len(np.unique(sel)) == k          # [R6-adjacent: no silent shrink]
        return sel
    cert65_u = top_by(cert, pool_u, NC, need_ok=True); cert65_b = top_by(cert, pool_b, NC, need_ok=True)
    cent65_u = top_by(cent, pool_u, NC); cent65_b = top_by(cent, pool_b, NC)
    ov_u = len(set(cert65_u) & set(clean65)); ov_b = len(set(cert65_b) & set(clean65))
    print(f"[R6] cert65∩clean65: unbiased {ov_u}/{NC}  biased {ov_b}/{NC}"
          + ("  -> P3 DEGENERATES to P1 (report as curation value, not cert-specific)" if ov_u == NC and ov_b == NC else ""),
          flush=True)

    static_arms = {"clean65": clean65, "unbiased130": pool_u, "biased130": pool_b,
                   "cert65_unbiased": cert65_u, "cert65_biased": cert65_b,
                   "cent65_unbiased": cent65_u, "cent65_biased": cent65_b}
    ARM_NAMES = list(static_arms) + ["rand65_unbiased", "rand65_biased"]   # [R4] redrawn per seed
    def purity(ix): return float((succ[ix] == 1).mean())
    for a, ix in static_arms.items():
        nt = int(sum(len(A[i]) for i in ix))
        print(f"  arm {a:16s} n={len(ix):3d}  purity={purity(ix):.3f}  transitions={nt}", flush=True)

    obs_all = np.concatenate([O[i] for i in np.where(valid)[0]])   # [R1] frozen stats from the union
    mu = torch.tensor(obs_all.mean(0, keepdims=True), device=DEV)
    sd = torch.tensor(obs_all.std(0, keepdims=True) + 1e-6, device=DEV)

    env = gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state", control_mode="pd_ee_delta_pose")
    res = {a: [] for a in ARM_NAMES}; episodes = {a: [] for a in ARM_NAMES}
    for s in SEEDS:
        arms = dict(static_arms)
        arms["rand65_unbiased"] = pool_u[RNG(s * 13 + 1).choice(len(pool_u), NC, replace=False)]
        arms["rand65_biased"] = pool_b[RNG(s * 13 + 2).choice(len(pool_b), NC, replace=False)]
        for a in ARM_NAMES:
            m = train_bc(O, A, arms[a], mu, sd, seed=s)
            ep = eval_panel(m, mu, sd, env)
            episodes[a].append(ep); res[a].append(float(ep.mean()))
        print(f"seed {s}: " + " ".join(f"{a}={res[a][-1]:.3f}" for a in ARM_NAMES), flush=True)
    env.close()

    out = {"n_panel": N_PANEL, "updates": UPDATES, "noise": NOISE, "seeds": SEEDS, "NC": NC,
           "frozen_norm": True, "signed_mean_dose_unbiased": signed_mean,
           "overlap_cert_clean": {"unbiased": ov_u, "biased": ov_b},
           "stale_excluded": int(stale.sum()),
           "arm_purity": {a: purity(ix) for a, ix in static_arms.items()}}
    for a in ARM_NAMES:
        v = np.array(res[a]); out[a + "_mean"] = float(v.mean()); out[a + "_std"] = float(v.std()); out[a + "_all"] = v.tolist()
    PAIRS = [("P1", "unbiased130", "biased130"), ("P2a", "cert65_biased", "biased130"),
             ("P2b", "cert65_biased", "cent65_biased"), ("cert_u_vs_cent_u", "cert65_unbiased", "cent65_unbiased"),
             ("cert_b_vs_rand_b", "cert65_biased", "rand65_biased"), ("clean_vs_unb", "clean65", "unbiased130")]
    for nm, x, y in PAIRS:
        d = np.array(res[x]) - np.array(res[y])
        ex = np.concatenate(episodes[x]); ey = np.concatenate(episodes[y])       # [R3] McNemar cells
        out[nm] = dict(x=x, y=y, mean=float(d.mean()), std=float(d.std()),
                       n_pos=int((d > 0).sum()), n_tie=int((d == 0).sum()),
                       mcnemar_b=int(((ex == 1) & (ey == 0)).sum()), mcnemar_c=int(((ex == 0) & (ey == 1)).sum()))
    dv = (np.array(res["cert65_biased"]) - np.array(res["biased130"])) - \
         (np.array(res["cert65_unbiased"]) - np.array(res["unbiased130"]))
    out["P3"] = dict(mean=float(dv.mean()), std=float(dv.std()), n_pos=int((dv > 0).sum()), n_tie=int((dv == 0).sum()))
    np.savez(f"{C01}/placeyaw_bc_bias_episodes.npz", **{a: np.array(episodes[a]) for a in ARM_NAMES})
    json.dump(out, open(f"{C01}/placeyaw_bc_bias.json", "w"), indent=2)
    print("\n=== CURATION VALUE vs CORRUPTION BIAS (v2: frozen norm, fixed updates, shared panel) ===")
    for a in ARM_NAMES:
        print(f"  {a:16s} {out[a+'_mean']:.3f}+-{out[a+'_std']:.3f}")
    for nm, x, y in PAIRS:
        d = out[nm]
        print(f"  {nm:18s} {x} - {y} = {d['mean']:+.3f}+-{d['std']:.3f}  pos {d['n_pos']}/{len(SEEDS)} "
              f"tie {d['n_tie']}  McNemar b/c {d['mcnemar_b']}/{d['mcnemar_c']}")
    print(f"  P3 (cert_b-all_b)-(cert_u-all_u) = {out['P3']['mean']:+.3f}+-{out['P3']['std']:.3f} "
          f"pos {out['P3']['n_pos']}/{len(SEEDS)}")
    print("__BIAS_BC_DONE__", flush=True)


if __name__ == "__main__":
    main()
