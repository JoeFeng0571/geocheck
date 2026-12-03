"""GeoCheck closed-loop CORE: does the certificate SELECT the correct action / REJECT hallucinations?
Per mover, build a candidate set {true action} U {distractors}; score each candidate by the certificate
(Chamfer(cand.X0, X1)/static); pick argmin. Report top-1 selection accuracy and the true action's rank.
Distractors = perturbed-true at eps in {0.5,1,2} (hard) + other scenes' GT actions (easy). This is the
'certificate makes a correct decision' result that turns the certificate from analysis into a method.
Reuse geocheck_gate0_scenes.npz + frozen pi3 + RANSAC weld to world frame (no GT mask).
"""
import os, sys, json, argparse
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "/root/autodl-tmp/predrep/code/Pi3")
import numpy as np, torch
DEV = "cuda"; RNG = lambda s: np.random.RandomState(s)


def umeyama(src, dst):
    src = np.asarray(src, np.float64); dst = np.asarray(dst, np.float64)
    ms = src.mean(0); md = dst.mean(0); Sc = src - ms; Dc = dst - md
    Sig = (Dc.T @ Sc) / len(src); U, Dd, Vt = np.linalg.svd(Sig); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: S[2, 2] = -1
    R = U @ S @ Vt; vs = (Sc ** 2).sum() / len(src)
    a = np.trace(np.diag(Dd) @ S) / (vs + 1e-12); t = md - a * R @ ms
    return a, R, t


def apply_sim(a, R, t, P): return (a * (R @ P.T)).T + t


def chamfer(A, B, cap=1200, seed=0):
    r = RNG(seed)
    if len(A) > cap: A = A[r.choice(len(A), cap, replace=False)]
    if len(B) > cap: B = B[r.choice(len(B), cap, replace=False)]
    d = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)); return float(0.5 * (d.min(1).mean() + d.min(0).mean()))


def ransac_sim(src, dst, iters=120, thr=None, seed=0):
    r = RNG(seed); n = len(src)
    if thr is None: thr = 0.03 * float(np.linalg.norm(dst.max(0) - dst.min(0)) + 1e-9)
    bi, b = None, -1
    for _ in range(iters):
        idx = r.choice(n, min(6, n), replace=False)
        try: a, R, t = umeyama(src[idx], dst[idx])
        except Exception: continue
        e = np.linalg.norm(apply_sim(a, R, t, src) - dst, axis=1); inl = e < thr; c = int(inl.sum())
        if c > b: b, bi = c, inl
    return umeyama(src[bi], dst[bi])


def yaw(ang):
    c, s = np.cos(ang), np.sin(ang); R = np.eye(4); R[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; return R


def icp_residual(src, dst, iters=40, cap=600, seed=0, trim=0.2):
    """BASELINE: STRONG point-to-point ICP (40 iters + centroid pre-alignment + trimmed 20% correspondences,
    matching the mechanism figure's converged ICP -- NOT a strawman). ICP re-fits each candidate, ABSORBING
    its action error -> residual ~candidate-invariant -> cannot select the true action (FACT 2504.06627)."""
    r = RNG(seed)
    if len(src) > cap: src = src[r.choice(len(src), cap, replace=False)]
    if len(dst) > cap: dst = dst[r.choice(len(dst), cap, replace=False)]
    Scur = src.astype(np.float64).copy()
    Scur = Scur - Scur.mean(0) + dst.mean(0)                           # centroid pre-alignment
    for _ in range(iters):
        d = np.sqrt(((Scur[:, None] - dst[None]) ** 2).sum(-1)); nnd = d.min(1); nn = d.argmin(1)
        keep = nnd <= np.quantile(nnd, 1 - trim)                       # trimmed: drop worst 20% correspondences
        try: a, R, t = umeyama(Scur[keep], dst[nn][keep])
        except Exception: break
        Scur = apply_sim(a, R, t, Scur)
    d = np.sqrt(((Scur[:, None] - dst[None]) ** 2).sum(-1))
    return float(d.min(1).mean())


@torch.no_grad()
def run_pi3(model, imgs_np):
    x = torch.from_numpy(imgs_np).float().permute(0, 3, 1, 2).div(255.0).to(DEV)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16): res = model(x[None])
    return res["points"][0].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="/root/autodl-tmp/predrep/c01/geocheck_gate0_scenes.npz")
    ap.add_argument("--out", default="/root/autodl-tmp/predrep/c01/geocheck_select.json")
    ap.add_argument("--limit", type=int, default=120)
    a = ap.parse_args()
    from pi3.models.pi3 import Pi3
    model = Pi3.from_pretrained("yyfz233/Pi3").to(DEV).eval()
    D = np.load(a.scenes)
    imgs = D["images"]; wpts = D["world_pts"]; aabb = D["aabb"]; radius = D["radius"]
    action = D["action"]; mover_cnt = D["mover_cnt"]
    S = min(a.limit, imgs.shape[0])
    # pool of GT actions (easy distractors)
    pool = [action[si, j] for si in range(S) for j in range(int(mover_cnt[si]))]
    cert_correct = 0; icp_correct = 0; cert_correct_hard = 0; icp_correct_hard = 0; total = 0; ranks = []
    print(f"=== certificate vs ICP action-selection: {S} scenes, |pool|={len(pool)} ===", flush=True)
    for si in range(S):
        nm = int(mover_cnt[si])
        if nm == 0: continue
        v0 = (~np.isnan(wpts[si, 0][..., 0])).ravel(); v1 = (~np.isnan(wpts[si, 1][..., 0])).ravel()
        G0 = wpts[si, 0].reshape(-1, 3); G1 = wpts[si, 1].reshape(-1, 3)
        P0 = run_pi3(model, imgs[si, 0]).reshape(-1, 3); P1 = run_pi3(model, imgs[si, 1]).reshape(-1, 3)
        val0 = np.where(v0)[0]; val1 = np.where(v1)[0]
        s0 = val0[RNG(si).choice(len(val0), min(3000, len(val0)), replace=False)]
        s1 = val1[RNG(si + 1).choice(len(val1), min(3000, len(val1)), replace=False)]
        gw0 = ransac_sim(P0[s0], G0[s0], seed=si); gw1 = ransac_sim(P1[s1], G1[s1], seed=si + 1)
        for j in range(nm):
            c0 = aabb[si, j, 0]; c1 = aabb[si, j, 1]; r = radius[si, j]
            o0 = np.where(v0 & (np.linalg.norm(G0 - c0, axis=-1) <= r))[0]
            o1 = np.where(v1 & (np.linalg.norm(G1 - c1, axis=-1) <= r))[0]
            if len(o0) < 60 or len(o1) < 60: continue
            o0 = o0[RNG(si).choice(len(o0), min(600, len(o0)), replace=False)]
            o1 = o1[RNG(si + 1).choice(len(o1), min(600, len(o1)), replace=False)]
            O0 = apply_sim(*gw0, P0[o0]); O1 = apply_sim(*gw1, P1[o1])
            A = action[si, j]
            rr = RNG(si * 13 + j)
            cands = [A]
            # hard distractors: perturbed-true at eps {0.5,1,2}
            for e in (0.5, 1.0, 2.0):
                dth = rr.uniform(-0.5, 0.5); dt = rr.uniform(-0.15, 0.15, 3); dt[2] = 0
                Ap = (yaw(e * dth) @ A).copy(); Ap[:3, 3] = A[:3, 3] + e * dt; cands.append(Ap)
            # easy distractors: 4 random other-scene GT actions
            for _ in range(4):
                cands.append(pool[rr.randint(len(pool))])
            tcands = [(C[:3, :3] @ O0.T).T + C[:3, 3] for C in cands]
            cert_scores = [chamfer(P, O1, seed=si) for P in tcands]               # ours: held-out, non-optimized
            icp_scores = [icp_residual(P, O1, seed=si) for P in tcands]           # baseline: ICP re-optimized
            co = np.argsort(cert_scores); io = np.argsort(icp_scores)
            cert_correct += (int(co[0]) == 0); icp_correct += (int(io[0]) == 0)
            # HARD-ONLY: select among {true + 3 perturbed-true} (cands[:4]); exclude easy other-scene distractors
            cert_correct_hard += int(np.argmin(cert_scores[:4]) == 0); icp_correct_hard += int(np.argmin(icp_scores[:4]) == 0)
            total += 1; ranks.append(int(np.where(co == 0)[0][0]) + 1)
        if (si + 1) % 30 == 0:
            print(f"  {si+1}/{S} cert_acc~{cert_correct/max(total,1):.3f} icp_acc~{icp_correct/max(total,1):.3f}", flush=True)
    cacc = cert_correct / max(total, 1); iacc = icp_correct / max(total, 1)
    cacc_h = cert_correct_hard / max(total, 1); iacc_h = icp_correct_hard / max(total, 1)
    out = {"n": total, "n_candidates": 8, "chance": 0.125,
           "cert_top1_accuracy": cacc, "icp_baseline_top1_accuracy": iacc,
           "n_candidates_hard": 4, "chance_hard": 0.25,
           "cert_top1_accuracy_HARD_only": cacc_h, "icp_baseline_top1_accuracy_HARD_only": iacc_h,
           "mean_true_rank_cert": float(np.mean(ranks)) if ranks else float("nan")}
    print("\n=== RESULTS ===", flush=True)
    print(f"  8-way (1 true + 3 perturbed + 4 other-scene):  CERT top-1 = {cacc:.3f}  |  ICP(strong) = {iacc:.3f}  (chance 0.125)", flush=True)
    print(f"  HARD-only (true vs 3 perturbed-true):          CERT top-1 = {cacc_h:.3f}  |  ICP(strong) = {iacc_h:.3f}  (chance 0.25)", flush=True)
    print(f"  -> if ICP ~ chance, it cannot select the true action because it re-optimizes (FACT 2504.06627),", flush=True)
    print(f"     empirically proving the held-out non-optimized residual is the contribution.", flush=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"[saved] {a.out}\n__SELECT_DONE__", flush=True)


if __name__ == "__main__":
    main()
