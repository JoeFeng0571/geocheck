"""YAW DOSE-RESPONSE for the certificate + the ACCEPT-RULE (rho=1) stress test on in-place rotation.

Two payoffs in one run (per author redirect):
  (A) RESOLUTION curve: sweep an in-place YAW error theta on the manipulated object and measure how the
      paper's certificate  cert(cand)=Chamfer(cand(O0), O1)/Chamfer(O0, O1)  (monocular RGB -> frozen pi3,
      NON-re-optimized: action A is the ground-truth render action, never fitted to O0/O1) separates
      wrong-yaw from correct. Reports (i) accept rate of the TRUE action (cert_true<=rho), (ii) reject
      rate of ROT(theta) (cert_rot>rho), (iii) pairwise cert_rot>cert_true. The theta where reject rate
      crosses 0.75 is THIS task's rotation floor -> compare to Table 3 (SAFE-Franka 3D floor 11.5deg).
  (B) ACCEPT-RULE / denominator stress (the reviewer's first poke): on in-place rotation the denominator
      raw_static=Chamfer(O0,O1) is the object's REAL motion; log its distribution, the abstain rate under
      the pre-registered guard (n_held<30 or raw_static<1e-6), and whether cert_true is stably <rho.
  CONTROL: centroid(ROT theta)-centroid(TRUE)=0 EXACTLY at every theta (rotation about the object's own
      centroid) -> centroid is chance at EVERY dose, not just at 90deg. If any theta gives centroid a
      non-tie, the run is suspect.

Reuses geocheck_div_scenes.npz (150 scenes, 4 geometry families) + geocheck_select cert functions, the
exact machinery already validated by rot_opponent_div.json (cert 0.997 vs centroid 0.245).
"""
import os, sys, json
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "/root/autodl-tmp/predrep/code/Pi3")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
import numpy as np
from geocheck_select import apply_sim, chamfer, ransac_sim, run_pi3, RNG

DEV = "cuda"; C01 = "/root/autodl-tmp/predrep/c01"; RHO = 1.0
THETA = [3, 5, 8, 11, 15, 20, 30, 45, 60, 90]
FAM = ["box", "L", "step", "square"]


def rot_about_z(P, deg):
    """In-place YAW: rotate P by deg about the world-z axis through P's OWN centroid. First moment exactly
    preserved -> a centroid is blind by identity, at any deg (matches the place-at-yaw task's failure)."""
    th = np.radians(deg); c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    ctr = P.mean(0)
    return (R @ (P - ctr).T).T + ctr


def main():
    from pi3.models.pi3 import Pi3
    model = Pi3.from_pretrained("yyfz233/Pi3").to(DEV).eval()
    D = np.load(C01 + "/geocheck_div_scenes.npz")
    imgs = D["images"]; wpts = D["world_pts"]; aabb = D["aabb"]; radius = D["radius"]
    action = D["action"]; mover_cnt = D["mover_cnt"]; mover_fam = D["mover_fam"]

    rows = []            # per-mover records
    abstain = 0; considered = 0
    for si in range(imgs.shape[0]):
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
            considered += 1
            c0 = aabb[si, j, 0]; c1 = aabb[si, j, 1]; r = radius[si, j]; fam = int(mover_fam[si, j])
            o0 = np.where(v0 & (np.linalg.norm(G0 - c0, axis=-1) <= r))[0]
            o1 = np.where(v1 & (np.linalg.norm(G1 - c1, axis=-1) <= r))[0]
            # PRE-REGISTERED ABSTAIN GUARD (same as rotcert2d.py:351): < 30 held-out points either side
            if len(o0) < 30 or len(o1) < 30:
                abstain += 1; continue
            o0 = o0[RNG(si).choice(len(o0), min(600, len(o0)), replace=False)]
            o1 = o1[RNG(si + 1).choice(len(o1), min(600, len(o1)), replace=False)]
            O0 = apply_sim(*gw0, P0[o0]); O1 = apply_sim(*gw1, P1[o1])
            A = action[si, j]
            raw_static = chamfer(O0, O1, seed=si)                  # denominator = object's REAL motion
            if raw_static < 1e-6:                                  # floor guard (rotcert2d.py:354)
                abstain += 1; continue
            AO0 = (A[:3, :3] @ O0.T).T + A[:3, 3]                  # true action applied to held-out start pts
            cert_true = float(chamfer(AO0, O1, seed=si) / (raw_static + 1e-9))
            cent_true = float(np.linalg.norm(AO0.mean(0) - O1.mean(0)))
            rec = dict(si=si, j=j, fam=fam, n_held=int(min(len(o0), len(o1))), raw_static=float(raw_static),
                       cert_true=cert_true, cent_true=cent_true, cert_rot={}, cent_rot={})
            for th in THETA:
                RO = rot_about_z(AO0, th)                          # in-place yaw of the transported object
                rec["cert_rot"][th] = float(chamfer(RO, O1, seed=si) / (raw_static + 1e-9))
                rec["cent_rot"][th] = float(np.linalg.norm(RO.mean(0) - O1.mean(0)))
            rows.append(rec)
        if (si + 1) % 30 == 0:
            print(f"  scene {si+1}  movers={len(rows)}  abstain={abstain}", flush=True)

    n = len(rows)
    accept_true = np.mean([r["cert_true"] <= RHO for r in rows])
    cert_true_med = float(np.median([r["cert_true"] for r in rows]))
    raw_med = float(np.median([r["raw_static"] for r in rows]))
    nheld_med = float(np.median([r["n_held"] for r in rows]))
    curve = {}
    for th in THETA:
        cr = np.array([r["cert_rot"][th] for r in rows])
        reject = float(np.mean(cr > RHO))                          # accept-rule resolution
        pair = float(np.mean([r["cert_rot"][th] > r["cert_true"] for r in rows]))
        cent_reject = float(np.mean([r["cent_rot"][th] > r["cent_true"] + 1e-6 for r in rows]))
        cent_tie = float(np.mean([abs(r["cent_rot"][th] - r["cent_true"]) < 1e-6 for r in rows]))
        curve[th] = dict(cert_reject=reject, cert_pairwise=pair, cent_reject=cent_reject, cent_tie=cent_tie,
                         cert_rot_med=float(np.median(cr)))
    # rotation floor: smallest theta with cert reject rate >= 0.75
    floor = next((th for th in THETA if curve[th]["cert_reject"] >= 0.75), None)
    byfam = {}
    for f in range(4):
        rf = [r for r in rows if r["fam"] == f]
        if not rf: continue
        byfam[FAM[f]] = {th: float(np.mean([r["cert_rot"][th] > r["cert_true"] for r in rf])) for th in THETA}

    out = dict(n_movers=n, considered=considered, abstain=abstain, abstain_rate=abstain / max(considered, 1),
               rho=RHO, accept_true_rate=float(accept_true), cert_true_median=cert_true_med,
               raw_static_median=raw_med, n_held_median=nheld_med, floor_deg_reject075=floor,
               curve=curve, byfam=byfam)
    json.dump(out, open(C01 + "/placeyaw_dose.json", "w"), indent=2)
    print("\n" + "=" * 74)
    print(f"YAW DOSE-RESPONSE  n={n} movers  abstain {abstain}/{considered} ({100*out['abstain_rate']:.1f}%)")
    print(f"ACCEPT-RULE health:  true-action accept (cert<=1) = {accept_true:.3f}   cert_true median = {cert_true_med:.3f}")
    print(f"  denominator raw_static median = {raw_med:.4f}   n_held median = {nheld_med:.0f}")
    print("=" * 74)
    print(f"{'theta':>6} {'cert_reject':>12} {'pairwise':>10} {'cert_rot_med':>13} {'cent_reject':>12} {'cent_tie':>9}")
    for th in THETA:
        c = curve[th]
        print(f"{th:>6} {c['cert_reject']:>12.3f} {c['cert_pairwise']:>10.3f} {c['cert_rot_med']:>13.3f} "
              f"{c['cent_reject']:>12.3f} {c['cent_tie']:>9.3f}")
    print(f"\nROTATION FLOOR (cert reject>=0.75): {floor} deg   [Table 3 SAFE-Franka 3D floor = 11.5 deg]")
    print("by family (pairwise cert_rot>cert_true):")
    for fam, cv in byfam.items():
        print(f"  {fam:<8} " + " ".join(f"{th}:{cv[th]:.2f}" for th in [5, 11, 20, 45]))
    print("__DOSE_DONE__", flush=True)


if __name__ == "__main__":
    main()
