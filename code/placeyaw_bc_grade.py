"""THE dose-graded downstream test: can OUTCOME-curation (cert) beat PROVENANCE-curation (the corrupt
label)? Only this pool can ask it -- 40 of its 200 corrupt demos land INSIDE the 15deg success tolerance
(dose ~ U[2,60]deg), so `label` and `outcome` name different sets:

    outcome-good  = succ==1                  -> 60 clean_success + 40 corrupt_success = 100 usable demos
    label-clean   = corrupt==0               -> 60 demos  (throws away 40 usable ones)

The cert cannot read the label (its inputs are O0, O1, T_goal, T_start), and placeyaw_cert_grade.json shows
it tracks outcome (AUROC 0.986) better than label (0.947), with corrupt_success (0.0116) overlapping
clean_success (0.0097) and disjoint from corrupt_fail (0.0190). So cert's top-100 should approximate the
outcome-good set and BEAT label-curation.

ARMS decompose "more data" from "better data" -- cert@100 beating label@60 is worthless on its own, since
the sanity showed BC is strongly data-limited in this range (20 demos -> 0.10, 130 -> 0.833):
    outcome_oracle(100)  the true ceiling: every demo that achieved the goal
    cert100 / cent100 / random100   same budget as the oracle -- did cert pick the RIGHT 100?
    label_clean(60)      what provenance-curation actually gives you
    cert60               SAME budget as label_clean -- equal-quality check, isolates the size effect
    all(260)             no curation
Reading: cert60 ~= label_clean (equal quality at equal budget) AND cert100 > cert60 (the recovered 40 help)
AND cert100 ~= outcome_oracle (it found the right ones) => cert100 > label_clean is causally attributable
to outcome-reading, not to a size confound.
"""
import os, sys, json, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
import h5py, torch, torch.nn as nn, gymnasium as gym
import placeyaw_pool  # noqa  registers PlaceYawPool-v0
DEV = "cuda"; C01 = "/root/autodl-tmp/predrep/c01"; RNG = lambda s: np.random.RandomState(s)
N_EVAL = 30; EPOCHS = int(os.environ.get("PY_EPOCHS", 300))
NOISE = float(os.environ.get("PYBC_NOISE", 0.2))   # 0.2 is REQUIRED; at 0.0 every arm collapses to ~0.03
TAG = os.environ.get("PY_TAG", "grade")
SEEDS = [int(x) for x in os.environ.get("PY_SEEDS", "1,2,3,4,5,6,7,8").split(",")]  # 8 = the flagship's n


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


def train_bc(O, A, idx, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(np.concatenate([O[i] for i in idx]), device=DEV)
    Y = torch.tensor(np.concatenate([A[i] for i in idx]), device=DEV)
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6
    m = BC(X.shape[1], Y.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(EPOCHS):
        p = torch.randperm(len(X), device=DEV)
        for b in range(0, len(X), 512):
            bi = p[b:b + 512]; xb = (X[bi] - mu) / sd
            if NOISE > 0: xb = xb + NOISE * torch.randn_like(xb)
            opt.zero_grad(); ((m(xb) - Y[bi]) ** 2).mean().backward(); opt.step()
    return m, mu, sd


def _obs_np(env):
    o = env.unwrapped.get_obs()
    if torch.is_tensor(o): o = o.detach().cpu().numpy()
    return np.asarray(o, dtype=np.float32).ravel()


@torch.no_grad()
def eval_bc(m, mu, sd, env, seed):
    s = 0
    for e in range(N_EVAL):
        env.reset(seed=seed * 10000 + e)
        for t in range(200):
            o = torch.tensor(_obs_np(env), device=DEV)[None]
            a = m((o - mu) / sd)[0].cpu().numpy()
            _, _, term, trunc, _ = env.step(np.clip(a, -1, 1))
            if bool(term) or bool(trunc): break
        s += int(env.unwrapped.evaluate()["success"].item())
    return s / N_EVAL


def main():
    O, A, ids = load_ee(TAG)
    L = np.load(f"{C01}/placeyaw_labels_{TAG}.npz")
    # NB: succ carries a -1 sentinel for plan-failed episodes -> test ==1/==0, never .sum()
    corr, succ, planfail = L["corrupt"], L["succ"], L["planfail"]
    dose = L["dose"] if "dose" in L.files else np.full(len(succ), np.nan)
    C = np.load(f"{C01}/placeyaw_cert_{TAG}.npz"); cert = C["cert_num"]; okc = C["ok"]
    p1, goal = L["p1"], L["goal"]
    cent = np.linalg.norm(p1[:, :2, 3] - goal[:, :2], axis=1)

    assert (ids == np.arange(len(succ))).all(), f"h5/label misalignment: {len(ids)} vs {len(succ)}"
    valid = planfail == 0
    outcome_good = np.where(valid & (succ == 1))[0]        # 60 clean_succ + 40 corrupt_succ = the TRUE set
    label_clean = np.where(valid & (corr == 0))[0]         # 60 -- what provenance-curation keeps
    K_BIG, K_SMALL = len(outcome_good), len(label_clean)
    vidx = np.where(valid)[0]
    cert_ok = okc & valid
    cert_sorted = np.where(cert_ok)[0][np.argsort(cert[cert_ok])]
    cent_sorted = vidx[np.argsort(cent[vidx])]
    arms = {"outcome_oracle": outcome_good, "cert100": cert_sorted[:K_BIG], "cent100": cent_sorted[:K_BIG],
            "random100": vidx[RNG(7).choice(len(vidx), K_BIG, replace=False)],
            "label_clean": label_clean, "cert60": cert_sorted[:K_SMALL], "all": vidx}
    # purity is OUTCOME-defined here: a corrupt-but-succeeded demo is a GOOD demo to keep
    def purity(ix): return float((succ[ix] == 1).mean())
    def n_recovered(ix): return int(((succ[ix] == 1) & (corr[ix] == 1)).sum())
    print(f"tag={TAG} trajs={len(O)} obs={O[0].shape[1]} act={A[0].shape[1]} noise={NOISE}", flush=True)
    print(f"cells: clean_succ={int((valid&(corr==0)&(succ==1)).sum())} corrupt_succ={int((valid&(corr==1)&(succ==1)).sum())} "
          f"corrupt_fail={int((valid&(corr==1)&(succ==0)).sum())}", flush=True)
    for a, ix in arms.items():
        print(f"  arm {a:15s} n={len(ix):3d}  outcome_purity={purity(ix):.3f}  recovered_corrupt_succ={n_recovered(ix):2d}", flush=True)

    env = gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state", control_mode="pd_ee_delta_pose")
    res = {a: [] for a in arms}
    for s in SEEDS:
        for a, ix in arms.items():
            m, mu, sd = train_bc(O, A, ix, seed=s)
            res[a].append(eval_bc(m, mu, sd, env, s))
        print(f"seed {s}: " + " ".join(f"{a}={res[a][-1]:.3f}" for a in arms), flush=True)
    env.close()

    out = {"tag": TAG, "n_eval": N_EVAL, "noise": NOISE, "seeds": SEEDS, "paired": True,
           "K_BIG": K_BIG, "K_SMALL": K_SMALL,
           "arm_n": {a: int(len(ix)) for a, ix in arms.items()},
           "arm_outcome_purity": {a: purity(ix) for a, ix in arms.items()},
           "arm_recovered_corrupt_succ": {a: n_recovered(ix) for a, ix in arms.items()},
           "cert100_vs_oracle_overlap": int(len(set(arms["cert100"].tolist()) & set(outcome_good.tolist())))}
    for a in arms:
        v = np.array(res[a]); out[a + "_mean"] = float(v.mean()); out[a + "_std"] = float(v.std()); out[a + "_all"] = v.tolist()
    # SUPERIORITY pairs (hypothesis: x > y) get the every-seed sign test: all-8-positive => p=1/256 one-sided.
    # EQUIVALENCE pairs (hypothesis: x == y) must NOT be read that way -- when the hypothesis HOLDS the
    # every-seed flag is False by construction. Report the paired mean and the tie count for those instead.
    SUP = [("oracle_vs_label", "outcome_oracle", "label_clean"),   # is outcome-curation worth it AT ALL?
           ("cert100_vs_label", "cert100", "label_clean"),         # the practical headline
           ("cert100_vs_cert60", "cert100", "cert60"),             # do the recovered 40 actually help?
           ("cert100_vs_cent100", "cert100", "cent100"),           # control, equal budget
           ("cert100_vs_random100", "cert100", "random100"),       # control, equal budget
           ("cert100_vs_all", "cert100", "all")]
    EQV = [("cert100_vs_oracle", "cert100", "outcome_oracle"),     # did cert FIND the outcome-good set?
           ("cert60_vs_label", "cert60", "label_clean")]           # equal budget => equal quality?
    for nm, x, y in SUP:
        d = np.array(res[x]) - np.array(res[y])
        out[nm] = dict(kind="superiority", mean=float(d.mean()), std=float(d.std()),
                       every_seed=bool((d > 0).all()), n_pos=int((d > 0).sum()), n_tie=int((d == 0).sum()),
                       n_seeds=len(SEEDS))
    for nm, x, y in EQV:
        d = np.array(res[x]) - np.array(res[y])
        out[nm] = dict(kind="equivalence", mean=float(d.mean()), std=float(d.std()),
                       max_abs=float(np.abs(d).max()), n_tie=int((d == 0).sum()), n_seeds=len(SEEDS))
    json.dump(out, open(f"{C01}/placeyaw_bc_grade.json", "w"), indent=2)
    print("\n=== OUTCOME-curation vs PROVENANCE-curation (dose-graded pool) ===")
    for a in arms:
        print(f"  {a:15s} n={out['arm_n'][a]:3d} outcome_purity={out['arm_outcome_purity'][a]:.2f} "
              f"recovered={out['arm_recovered_corrupt_succ'][a]:2d}  ->  {out[a+'_mean']:.3f}+-{out[a+'_std']:.3f}")
    print("\n  --- SUPERIORITY (sign test over seeds; all-8 => p=1/256) ---")
    for nm, x, y in SUP:
        d = out[nm]
        print(f"  {x:15s} - {y:15s} {d['mean']:+.3f}+-{d['std']:.3f}  pos {d['n_pos']}/{d['n_seeds']} "
              f"tie {d['n_tie']}  every_seed={d['every_seed']}")
    print("\n  --- EQUIVALENCE (hypothesis is EQUALITY: small |mean| and small max|d| support it) ---")
    for nm, x, y in EQV:
        d = out[nm]
        print(f"  {x:15s} - {y:15s} {d['mean']:+.3f}+-{d['std']:.3f}  max|d|={d['max_abs']:.3f} tie {d['n_tie']}/{d['n_seeds']}")
    print(f"\n  cert100 ∩ oracle = {out['cert100_vs_oracle_overlap']}/{K_BIG}   (how many of the outcome-good demos cert actually kept)")
    print("\n  READ: oracle>label AND cert100~=oracle AND cert60~=label AND cert100>cert60")
    print("     => cert100>label is caused by outcome-reading, not by a size confound.")
    print("     CAVEAT: the 40 recovered demos are within-tolerance but sloppy (dose 2-15deg), so they are")
    print("     NOISIER supervision than clean. oracle-vs-label is what tests whether that trade is worth it")
    print("     AT ALL -- it is independent of whether the cert can find them.")
    print("__GRADE_BC_DONE__", flush=True)


if __name__ == "__main__":
    main()
