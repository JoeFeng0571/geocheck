"""Q4 (review-3), the part not already covered: "failure analysis where the detector ... merges nearby
movers" / multi-mover ambiguity.

Already in the supplement (not re-run here): occlusion sweep (drop 0.2/0.4/0.6 of the observed cloud ->
0.965/0.953/0.934), mask erode/dilate +-20% -> 0.969/0.960, and a crop-centre localization-error sweep.
Those cover "the detector misses part of the object". What they do NOT cover is the opposite error: a
box that swallows a NEIGHBOURING moving object, so the scored cloud mixes two different rigid motions.

Experiment. In scenes with >= 2 movers, score mover j's action with a crop deliberately CONTAMINATED by
its nearest neighbour mover: take a fraction f of the scored points from the neighbour, 1-f from j
(f = 0, 0.1, 0.2, 0.3, 0.5), everything else identical (same weld, same held-out split, same candidates,
same seeds). f is the fraction of the scored cloud belonging to the wrong body -- the quantity a merged
detection actually produces.

Measured, per f:
  sel      8-way top-1 selection of mover j's true action        (chance 0.125)
  cert_t   certificate of the TRUE action (should rise with f: the neighbour's motion is unexplained)
  fr       false-reject rate of the TRUE action at the pre-registered rho=1
This is a graceful-degradation curve, not a defence: the honest question is at what contamination the
reading breaks, and whether it breaks LOUDLY (cert_t > 1 -> the pre-registered rule rejects and the
demo is dropped) or SILENTLY (sel collapses while cert_t stays < 1 -> a wrong action is accepted).

PREREG: we expect sel to degrade monotonically with f; the interesting question is loud vs silent. We
report whichever it is. No threshold is retuned afterwards.
"""
import json, os, sys
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "/root/autodl-tmp/predrep/code/Pi3")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
import numpy as np
from geocheck_select import apply_sim, ransac_sim, run_pi3, RNG
from geocheck_atlas import chamfer          # geocheck_select has no chamfer; use the atlas one (cap=200)

DEV = "cuda"; C01 = "/root/autodl-tmp/predrep/c01"
FRACS = [0.0, 0.1, 0.2, 0.3, 0.5]
OUT = C01 + "/multimover_contam.json"
N_CAND = 8


def perturb_T(T, eps, seed):
    r = RNG(seed); Tw = T.copy()
    d = r.randn(3); d /= (np.linalg.norm(d) + 1e-9)
    Tw[:3, 3] = T[:3, 3] + eps * d
    return Tw


def main():
    from pi3.models.pi3 import Pi3
    model = Pi3.from_pretrained("yyfz233/Pi3").to(DEV).eval()
    D = np.load(os.environ.get("MM_SCENES", C01 + "/geocheck_gate0_scenes.npz"))
    imgs = D["images"]; wpts = D["world_pts"]; aabb = D["aabb"]; radius = D["radius"]
    action = D["action"]; mover_cnt = D["mover_cnt"]
    print(f"scenes: {imgs.shape[0]}", flush=True)

    acc = {f: dict(sel=[], cert_t=[], fr=[]) for f in FRACS}
    n_pairs = 0
    for si in range(imgs.shape[0]):
        nm = int(mover_cnt[si])
        if nm < 2: continue                      # need a neighbour to be confused with
        v0 = (~np.isnan(wpts[si, 0][..., 0])).ravel(); v1 = (~np.isnan(wpts[si, 1][..., 0])).ravel()
        G0 = wpts[si, 0].reshape(-1, 3); G1 = wpts[si, 1].reshape(-1, 3)
        if v0.sum() < 200 or v1.sum() < 200: continue
        scale = float(np.linalg.norm(G0[v0].max(0) - G0[v0].min(0)) + 1e-9)
        P0 = run_pi3(model, imgs[si, 0]).reshape(-1, 3); P1 = run_pi3(model, imgs[si, 1]).reshape(-1, 3)
        val0 = np.where(v0)[0]; val1 = np.where(v1)[0]
        s0 = val0[RNG(si).choice(len(val0), min(3000, len(val0)), replace=False)]
        s1 = val1[RNG(si + 1).choice(len(val1), min(3000, len(val1)), replace=False)]
        gw0 = ransac_sim(P0[s0], G0[s0], seed=si); gw1 = ransac_sim(P1[s1], G1[s1], seed=si + 1)

        def obj_idx(G, v, c, r):
            o = np.where(v & (np.linalg.norm(G - c, axis=-1) <= r))[0]
            return o if len(o) >= 60 else None

        for j in range(nm):
            # nearest neighbour mover to j, by frame-0 centre distance
            others = [k for k in range(nm) if k != j]
            if not others: continue
            k = min(others, key=lambda k: np.linalg.norm(aabb[si, k, 0] - aabb[si, j, 0]))
            oj0 = obj_idx(G0, v0, aabb[si, j, 0], radius[si, j])
            oj1 = obj_idx(G1, v1, aabb[si, j, 1], radius[si, j])
            ok0 = obj_idx(G0, v0, aabb[si, k, 0], radius[si, k])
            ok1 = obj_idx(G1, v1, aabb[si, k, 1], radius[si, k])
            if any(x is None for x in (oj0, oj1, ok0, ok1)): continue
            rng = RNG(si * 53 + j)
            A = action[si, j]
            cands = [A] + [perturb_T(A, e * scale, seed=si * 17 + j * 7 + q)
                           for q, e in enumerate([0.06, 0.10, 0.15, 0.25, 0.35, 0.5, 0.7])]
            assert len(cands) == N_CAND, f"cand count {len(cands)} != N_CAND {N_CAND}"
            for f in FRACS:
                nj = int(round(600 * (1 - f))); nk = 600 - nj
                def mix(idx_j, idx_k, P, gw, sd):
                    a = idx_j[RNG(sd).choice(len(idx_j), min(nj, len(idx_j)), replace=False)]
                    # ransac_sim -> (a,R,t,inliers); apply_sim takes (a,R,t,P)
                    parts = [apply_sim(gw[0], gw[1], gw[2], P[a])]
                    if nk > 0:
                        b = idx_k[RNG(sd + 5).choice(len(idx_k), min(nk, len(idx_k)), replace=False)]
                        parts.append(apply_sim(gw[0], gw[1], gw[2], P[b]))
                    return np.concatenate(parts, 0)
                O0 = mix(oj0, ok0, P0, gw0, si)          # contaminated crop at frame 0
                O1 = mix(oj1, ok1, P1, gw1, si + 1)      # and at frame 1 (the merged box tracks both)
                Oh = O0[rng.permutation(len(O0))[len(O0) // 2:]]           # held-out half
                den = chamfer(Oh, O1, seed=si) + 1e-9
                sc = [chamfer(apply_sim(1, T[:3, :3], T[:3, 3], Oh), O1, seed=si) / den for T in cands]
                acc[f]["sel"].append(int(np.argmin(sc) == 0))
                acc[f]["cert_t"].append(float(sc[0]))
                acc[f]["fr"].append(int(sc[0] > 1.0))
            n_pairs += 1
        if (si + 1) % 15 == 0: print(f"  {si+1} pairs={n_pairs}", flush=True)

    out = dict(n_pairs=n_pairs, n_cand=N_CAND, chance=1.0 / N_CAND, fracs=FRACS, rows={})
    print("\n=== Q4: merged-detection (multi-mover) contamination ===")
    print(f"  n={n_pairs} mover pairs, 8-way selection (chance {1/N_CAND:.3f})")
    print(f"  {'contam f':>9} | {'sel':>6} | {'cert_true med':>13} | {'false-reject @rho=1':>19}")
    for f in FRACS:
        a = acc[f]
        r = dict(sel=round(float(np.mean(a["sel"])), 3), cert_true_med=round(float(np.median(a["cert_t"])), 3),
                 false_reject=round(float(np.mean(a["fr"])), 3), n=len(a["sel"]))
        out["rows"][f"{f:.1f}"] = r
        print(f"  {f:>9.1f} | {r['sel']:>6.3f} | {r['cert_true_med']:>13.3f} | {r['false_reject']:>19.3f}")
    s0 = out["rows"]["0.0"]["sel"]; s5 = out["rows"]["0.5"]["sel"]
    fr5 = out["rows"]["0.5"]["false_reject"]
    out["verdict"] = ("loud" if fr5 >= 0.5 else "silent") if s5 < s0 - 0.1 else "robust"
    print(f"\n  verdict: {out['verdict']}  "
          f"(sel {s0:.3f}->{s5:.3f} at f=0.5; the pre-registered rho=1 rejects {fr5:.0%} of those)")
    print("  'loud'  = contamination pushes the TRUE action past rho=1, so the demo is dropped, not mis-accepted.")
    print("  'silent'= selection collapses while cert stays <1 -> a merged detection can pass a wrong action.")
    json.dump(out, open(OUT, "w"), indent=1)
    print("__MULTIMOVER_DONE__", flush=True)


if __name__ == "__main__":
    main()
