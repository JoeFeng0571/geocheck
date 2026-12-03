"""S3: the REAL certificate (monocular RGB -> frozen pi3, held-out NON-re-optimized residual) applied to
each demo in the pool, end-to-end. Renders the manipulated block at its START (p0) and ACHIEVED (p1)
poses, runs pi3 per frame, welds to GT world_pts (RANSAC sim3), extracts the block cloud (O0, O1), and
scores the demo by whether the INTENDED GOAL action explains the achieved end:

    A_goal   = T_goal @ inv(T_start)                         # the action the demo was SUPPOSED to do
    cert_num = Chamfer( A_goal(O0_held), O1_held )           # dense held-out goal-residual (RANK by this)
    cert_rat = cert_num / Chamfer(O0_held, O1_held)          # the paper's ratio ( rho=1 does NOT transfer
                                                             #   to rotation -> we rank, per placeyaw_dose)
    centroid = || p1_xy - goal_xy ||                         # the baseline; blind to yaw by construction

Clean demo: achieved ~ goal -> cert_num small. Corrupt (wrong yaw): A_goal lands at the correct yaw,
O1 is at the wrong yaw -> cert_num large; centroid ~0 for BOTH. Reports detect-fail AUROC for each.
Saves placeyaw_cert.npz (per-demo scores) consumed by the BC rescue.
"""
import os, sys, json, numpy as np
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "/root/autodl-tmp/predrep/code/Pi3")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
sys.path.insert(0, "/root/autodl-tmp/predrep/killgate")
import trimesh
import render_controlled as RC
from geocheck_select import apply_sim, chamfer, ransac_sim, run_pi3, RNG

DEV = "cuda"; C01 = "/root/autodl-tmp/predrep/c01"
SC = 2.0; HX = (0.08, 0.025, 0.02); BH = (SC * HX[0], SC * HX[1], SC * HX[2]); BZ = BH[2]
V = 4; H = W = 518


def blockmesh():
    m = trimesh.creation.box(extents=(2 * BH[0], 2 * BH[1], 2 * BH[2]))
    m.visual.vertex_colors = np.array([220, 60, 60, 255], np.uint8); return m

def floormesh():
    m = trimesh.creation.box(extents=(3.0, 3.0, 0.02))
    m.visual.vertex_colors = np.array([120, 120, 120, 255], np.uint8); return m

def landmarks():
    """Fixed static reference objects (a ring) so the per-frame RANSAC sim3 weld is well-conditioned in
    the HORIZONTAL rotation -- a flat floor + one small block is nearly planar and the weld's yaw is
    underdetermined (that scrambles O0/O1 and breaks A_goal). Same pose in both frames -> pure anchors."""
    PAL = [(60, 160, 220), (80, 200, 90), (230, 200, 60), (180, 90, 210), (240, 140, 60)]
    objs = []; poses = []
    for k in range(5):
        ang = 2 * np.pi * k / 5; r = 0.6
        hz = 0.10 + 0.06 * (k % 3)
        m = trimesh.creation.box(extents=(0.14, 0.14, 2 * hz))
        m.visual.vertex_colors = np.array(list(PAL[k]) + [255], np.uint8)
        P = np.eye(4); P[:3, 3] = [r * np.cos(ang), r * np.sin(ang), hz]
        objs.append(dict(mesh=m, base_pose=P)); poses.append(P)
    return objs, poses

def yaw_of_T(T): return float(np.arctan2(T[1, 0], T[0, 0]))

def rpose(xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    P = np.eye(4); P[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; P[:3, 3] = [xy[0], xy[1], BZ]; return P


def auroc(neg, pos):
    neg = np.asarray(neg, float); pos = np.asarray(pos, float)
    if len(neg) < 2 or len(pos) < 2: return float("nan")
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main():
    SRC = os.environ.get("PY_CERT_SRC", "placeyaw_pool.npz")     # pool npz OR placeyaw_labels_<tag>.npz
    OUT = os.environ.get("PY_CERT_OUT", "placeyaw_cert")
    D = np.load(C01 + "/" + SRC, allow_pickle=True)
    p0 = D["p0"]; p1 = D["p1"]; goal = D["goal"]; succ = D["succ"]; corr = D["corrupt"]
    planfail = D["planfail"] if "planfail" in D.files else np.zeros(len(succ), int)
    n = len(succ)
    K = RC.intrinsics(H, W, 55.0)
    Pf = np.eye(4); Pf[:3, 3] = [0, 0, -0.01]
    from pi3.models.pi3 import Pi3
    model = Pi3.from_pretrained("yyfz233/Pi3").to(DEV).eval()
    cert_num = np.full(n, np.nan); cert_rat = np.full(n, np.nan); cent = np.full(n, np.nan); nheld = np.zeros(n, int)
    # Per-demo disposition. A single n_abstain field once conflated "never reached (PYCERT_LIMIT)" with
    # "attempted but low-support" and cost a full round of false-alarm analysis -- keep the causes SPLIT.
    NOT_REACHED, PLANFAIL, LOW_SUPPORT, DEGENERATE, SCORED = 0, 1, 2, 3, 4
    disp = np.zeros(n, int)                                      # defaults to NOT_REACHED
    ex = RC.ring_cameras(V, radius=1.7, height=1.15, look=(0, 0, BZ))
    LIM = int(os.environ.get("PYCERT_LIMIT", n))
    for i in range(min(n, LIM)):
        if planfail[i]: disp[i] = PLANFAIL; continue             # partial/failed-plan episodes: leave cert=nan
        s_xy = p0[i][:2, 3]; a_xy = p1[i][:2, 3]; g_xy = goal[i][:2]
        s_yaw = yaw_of_T(p0[i]); a_yaw = yaw_of_T(p1[i]); g_yaw = float(goal[i][2])
        ctr = (s_xy + a_xy + g_xy) / 3.0
        rp0 = rpose(SC * (s_xy - ctr), s_yaw); rp1 = rpose(SC * (a_xy - ctr), a_yaw); rg = rpose(SC * (g_xy - ctr), g_yaw)
        lm_objs, lm_poses = landmarks()
        objs = [dict(mesh=blockmesh(), base_pose=rp0)] + lm_objs + [dict(mesh=floormesh(), base_pose=Pf)]
        out = RC.render_scene(objs, [[rp0] + lm_poses + [Pf], [rp1] + lm_poses + [Pf]], ex, K, H, W)

        def frame_pts(f, bp):
            wpt = out["world_pts"][f].reshape(-1, 3); val = ~np.isnan(wpt[:, 0])
            P = run_pi3(model, out["images"][f]).reshape(-1, 3)
            vi = np.where(val)[0]
            if len(vi) < 100: return None
            ss = vi[RNG(i).choice(len(vi), min(3000, len(vi)), replace=False)]
            gw = ransac_sim(P[ss], wpt[ss], seed=i)
            bc = bp[:3, 3]; rad = 1.3 * float(np.linalg.norm(BH))
            # block ONLY: within radius of block centre AND above the floor (z>0.015) -- exclude floor pixels
            bi = np.where(val & (wpt[:, 2] > 0.015) & (wpt[:, 2] < 0.12) & (np.linalg.norm(wpt - bc, axis=1) <= rad))[0]
            if len(bi) < 30: return None
            if i < 4 and f == 1: print(f"    [dbg] demo{i} block_pts={len(bi)}", flush=True)
            bi = bi[RNG(i + 1).choice(len(bi), min(600, len(bi)), replace=False)]
            return apply_sim(*gw, P[bi])

        O0 = frame_pts(0, rp0); O1 = frame_pts(1, rp1)
        if O0 is None or O1 is None: disp[i] = LOW_SUPPORT; continue
        nheld[i] = min(len(O0), len(O1))
        rs = chamfer(O0, O1, seed=i)
        if rs < 1e-6: disp[i] = DEGENERATE; continue
        disp[i] = SCORED
        A = rg @ np.linalg.inv(rp0)
        AO0 = (A[:3, :3] @ O0.T).T + A[:3, 3]
        cert_num[i] = chamfer(AO0, O1, seed=i); cert_rat[i] = cert_num[i] / (rs + 1e-9)
        cent[i] = float(np.linalg.norm(a_xy - g_xy))
        if i < 6 or (i + 1) % 40 == 0:
            print(f"  demo {i} corrupt={int(corr[i])} succ={int(succ[i])}  cert_num={cert_num[i]:.4f} "
                  f"cert_rat={cert_rat[i]:.3f} cent={cent[i]:.4f} nheld={nheld[i]}", flush=True)

    ok = ~np.isnan(cert_num)
    assert (ok == (disp == SCORED)).all(), "disposition/cert disagree"
    cl = ok & (corr == 0) & (succ == 1); co = ok & (corr == 1)
    A_cert = auroc(cert_num[cl], cert_num[co]); A_cent = auroc(cent[cl], cent[co])
    A_cert_rat = auroc(cert_rat[cl], cert_rat[co])
    np.savez(C01 + "/" + OUT + ".npz", cert_num=cert_num, cert_rat=cert_rat, cent=cent, nheld=nheld, ok=ok,
             disp=disp)

    # --- FOUR-CELL: does the cert read OUTCOME (achieved geometry) or PROVENANCE (the corrupt label)? ---
    # succ uses a -1 sentinel for plan-failed episodes, so test succ==1 / succ==0 EXPLICITLY: a .sum() over
    # this array is not a count (that sentinel already caused one false alarm).
    cells = {"clean_success": (corr == 0) & (succ == 1), "clean_fail": (corr == 0) & (succ == 0),
             "corrupt_success": (corr == 1) & (succ == 1), "corrupt_fail": (corr == 1) & (succ == 0)}
    four = {}
    for nm, m in cells.items():
        mm = m & ok
        four[nm] = dict(n_pool=int(m.sum()), n_scored=int(mm.sum()),
                        cert_med=float(np.nanmedian(cert_num[mm])) if mm.any() else None,
                        cert_p25=float(np.nanpercentile(cert_num[mm], 25)) if mm.any() else None,
                        cert_p75=float(np.nanpercentile(cert_num[mm], 75)) if mm.any() else None,
                        cent_med=float(np.nanmedian(cent[mm])) if mm.any() else None)
    # outcome-AUROC: pool BOTH failure kinds as positives, ignoring provenance. If this ~= the label-AUROC,
    # the cert is reading achievement, not "was this demo tampered with".
    fail_any = ok & (succ == 0); succ_any = ok & (succ == 1)
    A_outcome = auroc(cert_num[succ_any], cert_num[fail_any])
    A_outcome_cent = auroc(cent[succ_any], cent[fail_any])

    res = dict(n_pool=int(n), n_attempted=int(min(n, LIM)), n_scored=int((disp == SCORED).sum()),
               n_not_reached=int((disp == NOT_REACHED).sum()), n_planfail=int((disp == PLANFAIL).sum()),
               n_abstained_low_support=int((disp == LOW_SUPPORT).sum()),
               n_abstained_degenerate=int((disp == DEGENERATE).sum()),
               abstain_rate_of_attempted=float(((disp == LOW_SUPPORT) | (disp == DEGENERATE)).sum() /
                                               max(1, (disp != NOT_REACHED).sum() - (disp == PLANFAIL).sum())),
               auroc_label_cert=A_cert, auroc_label_cert_ratio=A_cert_rat, auroc_label_centroid=A_cent,
               auroc_outcome_cert=A_outcome, auroc_outcome_centroid=A_outcome_cent,
               auroc_arm_n_clean_succ=int(cl.sum()), auroc_arm_n_corrupt=int(co.sum()),
               four_cell=four,
               cert_num_clean_med=float(np.nanmedian(cert_num[cl])) if cl.any() else None,
               cert_num_corr_med=float(np.nanmedian(cert_num[co])) if co.any() else None,
               cert_rat_clean_med=float(np.nanmedian(cert_rat[cl])) if cl.any() else None,
               cert_rat_corr_med=float(np.nanmedian(cert_rat[co])) if co.any() else None,
               cent_clean_med=float(np.nanmedian(cent[cl])) if cl.any() else None,
               cent_corr_med=float(np.nanmedian(cent[co])) if co.any() else None,
               nheld_med=float(np.median(nheld[ok])) if ok.any() else None)
    json.dump(res, open(C01 + "/" + OUT + ".json", "w"), indent=2)
    print("\n=== CERT ON DEMO POOL ===")
    print(f"pool {res['n_pool']}  attempted {res['n_attempted']}  scored {res['n_scored']}  "
          f"| not_reached {res['n_not_reached']}  planfail {res['n_planfail']}  "
          f"abstain(low_support) {res['n_abstained_low_support']}  abstain(degenerate) {res['n_abstained_degenerate']}")
    print(f"abstain rate among attempted non-planfail: {res['abstain_rate_of_attempted']:.3f}")
    print(f"\ndetect-fail AUROC vs LABEL:    cert(num) {A_cert:.3f} | cert(ratio) {A_cert_rat:.3f} | centroid {A_cent:.3f}")
    print(f"detect-fail AUROC vs OUTCOME:  cert(num) {A_outcome:.3f} | centroid {A_outcome_cent:.3f}")
    print("\n--- four-cell (cert reads outcome, not provenance, iff clean_fail sits WITH corrupt) ---")
    for nm, d in four.items():
        cm = f"{d['cert_med']:.4f}" if d["cert_med"] is not None else "  n/a "
        iqr = f"[{d['cert_p25']:.4f},{d['cert_p75']:.4f}]" if d["cert_med"] is not None else ""
        ce = f"{d['cent_med']:.4f}" if d["cent_med"] is not None else " n/a"
        print(f"  {nm:16s} n_pool={d['n_pool']:3d} n_scored={d['n_scored']:3d}  cert_med={cm} {iqr:22s} cent_med={ce}")
    print("__CERT_DONE__", flush=True)


if __name__ == "__main__":
    main()
