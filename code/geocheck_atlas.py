"""LAYER 1.2 -- CAPABILITY ATLAS of frozen FF-3D models as geometric action verifiers.
For each backbone B we measure, on the SAME gate0 scenes:
  sigma_B  = reconstruction-noise floor = median residual of the RANSAC-welded reconstruction vs GT world
             geometry on the static background, normalized by scene scale (dimensionless).
  eps*_B   = certificate RESOLUTION = smallest action-error (scene-scale units) at which the held-out cert
             separates true from wrong actions at AUROC >= 0.9 (interpolated from the dose-response curve).
  kappa_B  = eps*_B / sigma_B  = the Prop-2 resolution constant (how many noise-floors of action error the
             backbone needs to certify). Prop 2 predicts eps* ~ kappa * sigma with kappa an O(1), object-
             geometry-dependent constant -> the atlas tests whether a SINGLE kappa holds across a whole
             generation of 3D foundation models, turning "my method has a ~4cm limit" into "here is the
             resolution law that maps each FF-3D backbone's reconstruction noise to its verification limit."
One backbone per invocation (--backbone pi3|vggt|cut3r|dust3r) so a load failure never kills the others.
"""
import os, sys, json, argparse, tempfile
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "/root/autodl-tmp/predrep/code/Pi3")
import numpy as np, torch
DEV = "cuda"; RNG = lambda s: np.random.RandomState(s); C01 = "/root/autodl-tmp/predrep/c01"


def umeyama(src, dst):
    src = np.asarray(src, np.float64); dst = np.asarray(dst, np.float64)
    ms = src.mean(0); md = dst.mean(0); Sc = src - ms; Dc = dst - md
    Sig = (Dc.T @ Sc) / len(src); U, Dd, Vt = np.linalg.svd(Sig); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: S[2, 2] = -1
    R = U @ S @ Vt; vs = (Sc ** 2).sum() / len(src)
    a = np.trace(np.diag(Dd) @ S) / (vs + 1e-12); return a, R, md - a * R @ ms


def apply_sim(a, R, t, P): return (a * (R @ P.T)).T + t


def ransac_sim(src, dst, iters=120, thr=None, min_n=6, seed=0):
    r = RNG(seed); n = len(src)
    if thr is None: thr = 0.03 * float(np.linalg.norm(dst.max(0) - dst.min(0)) + 1e-9)
    best_inl, best = None, -1
    for _ in range(iters):
        idx = r.choice(n, min(min_n, n), replace=False)
        try: a, R, t = umeyama(src[idx], dst[idx])
        except Exception: continue
        err = np.linalg.norm(apply_sim(a, R, t, src) - dst, axis=1); inl = err < thr; c = int(inl.sum())
        if c > best: best, best_inl = c, inl
    a, R, t = umeyama(src[best_inl], dst[best_inl]); return a, R, t, best_inl


def chamfer(A, B, cap=200, seed=0):
    r = RNG(seed)
    if len(A) > cap: A = A[r.choice(len(A), cap, replace=False)]
    if len(B) > cap: B = B[r.choice(len(B), cap, replace=False)]
    d = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)); return 0.5 * (d.min(1).mean() + d.min(0).mean())


def auroc(t, w):
    t, w = np.asarray(t), np.asarray(w); return float((w[:, None] > t[None]).mean()) if len(t) and len(w) else float("nan")


# ----------------------- backbones -----------------------
def load_pi3():
    from pi3.models.pi3 import Pi3
    return Pi3.from_pretrained("yyfz233/Pi3").to(DEV).eval()


@torch.no_grad()
def run_pi3(m, imgs):
    x = torch.from_numpy(imgs).float().permute(0, 3, 1, 2).div(255.0).to(DEV)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16): res = m(x[None])
    return res["points"][0].float().cpu().numpy().reshape(-1, 3)


def load_vggt():
    sys.path.insert(0, "/root/autodl-tmp/predrep/code/vggt")
    from vggt.models.vggt import VGGT
    ck = "/root/autodl-tmp/predrep/ckpt/vggt"
    try: m = VGGT.from_pretrained(ck).to(DEV).eval()
    except Exception:
        import glob; from safetensors.torch import load_file
        m = VGGT(); m.load_state_dict(load_file(glob.glob(ck + "/*.safetensors")[0]), strict=False); m = m.to(DEV).eval()
    return m


@torch.no_grad()
def run_vggt(m, imgs):
    x = torch.from_numpy(imgs).float().permute(0, 3, 1, 2).div(255.0).to(DEV)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16): res = m(x[None])
    wp = res["world_points"][0] if "world_points" in res else res["points"][0]
    return wp.float().cpu().numpy().reshape(-1, 3)


def load_cut3r():
    CUT = "/root/autodl-tmp/predrep/code/CUT3R"; sys.path.insert(0, CUT); os.chdir(CUT)
    from add_ckpt_path import add_path_to_dust3r
    mp = CUT + "/src/cut3r_512_dpt_4_64.pth"; add_path_to_dust3r(mp)
    from src.dust3r.model import ARCroco3DStereo
    return ARCroco3DStereo.from_pretrained(mp).to(DEV).eval()


@torch.no_grad()
def run_cut3r(m, imgs):
    # imgs: (V,H,W,3) uint8 -> temp PNGs -> CUT3R load_images(512) -> inference -> pts3d_in_other_view
    from src.dust3r.inference import inference
    from src.dust3r.utils.image import load_images
    from PIL import Image
    paths = []
    td = tempfile.mkdtemp()
    for k, im in enumerate(imgs):
        p = os.path.join(td, f"{k}.png"); Image.fromarray(im).save(p); paths.append(p)
    views = load_images(paths, size=512)
    out, _ = inference(views, m, DEV)
    pts = []
    for o in out:
        p = o["pts3d_in_other_view"] if "pts3d_in_other_view" in o else o["pts3d"]
        pts.append(p.detach().float().cpu().numpy().reshape(-1, 3))
    return np.concatenate(pts, 0)


def load_dust3r():
    CUT = "/root/autodl-tmp/predrep/code/CUT3R"; sys.path.insert(0, CUT); os.chdir(CUT)
    from add_ckpt_path import add_path_to_dust3r
    add_path_to_dust3r(CUT + "/src/cut3r_512_dpt_4_64.pth")
    from src.dust3r.model import AsymmetricCroCo3DStereo
    return AsymmetricCroCo3DStereo.from_pretrained("/root/autodl-tmp/predrep/ckpt/dust3r.pth").to(DEV).eval()


@torch.no_grad()
def run_dust3r(m, imgs):
    from src.dust3r.inference import inference
    from src.dust3r.utils.image import load_images
    from PIL import Image
    td = tempfile.mkdtemp(); paths = []
    for k, im in enumerate(imgs):
        p = os.path.join(td, f"{k}.png"); Image.fromarray(im).save(p); paths.append(p)
    views = load_images(paths, size=512)
    # dust3r needs pairs; use the standard pair builder
    from src.dust3r.image_pairs import make_pairs
    pairs = make_pairs(views, scene_graph="complete", symmetrize=True)
    out = inference(pairs, m, DEV, batch_size=1)
    p = out["pred1"]["pts3d"].detach().float().cpu().numpy().reshape(-1, 3)
    return p


LOADERS = {"pi3": (load_pi3, run_pi3), "vggt": (load_vggt, run_vggt),
           "cut3r": (load_cut3r, run_cut3r), "dust3r": (load_dust3r, run_dust3r)}


def perturb_T(T, eps, seed):
    r = RNG(seed); Tw = T.copy()
    d = r.randn(3); d /= (np.linalg.norm(d) + 1e-9)
    Tw[:3, 3] = T[:3, 3] + eps * d                  # translation error of magnitude eps (scene-scale units)
    return Tw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(LOADERS))
    ap.add_argument("--scenes", default=C01 + "/geocheck_gate0_scenes.npz"); ap.add_argument("--limit", type=int, default=90)
    a = ap.parse_args()
    D = np.load(a.scenes); imgs = D["images"]; wpts = D["world_pts"]; aabb = D["aabb"]; radius = D["radius"]
    action = D["action"]; mover_cnt = D["mover_cnt"]
    S = min(a.limit, imgs.shape[0])
    load, run = LOADERS[a.backbone]; m = load()
    print(f"[{a.backbone}] loaded; {S} scenes", flush=True)
    EPS = [0.02, 0.04, 0.06, 0.10, 0.15, 0.25]      # action error in scene-scale units
    sigmas = []; cert_true = []; cert_wrong = {e: [] for e in EPS}
    for si in range(S):
        nm = int(mover_cnt[si])
        if nm == 0: continue
        try:
            v0 = (~np.isnan(wpts[si, 0][..., 0])).ravel(); v1 = (~np.isnan(wpts[si, 1][..., 0])).ravel()
            G0 = wpts[si, 0].reshape(-1, 3); G1 = wpts[si, 1].reshape(-1, 3)
            if v0.sum() < 200 or v1.sum() < 200: continue
            scale = float(np.linalg.norm(G0[v0].max(0) - G0[v0].min(0)) + 1e-9)
            P0 = run(m, imgs[si, 0]); P1 = run(m, imgs[si, 1])
            if len(P0) != len(G0):                          # resolution mismatch (cut3r 512 vs 518): match by subsample
                k = min(len(P0), v0.sum());
            # ---- sigma: weld P0->G0 on static valid bg, residual of inliers / scale ----
            val0 = np.where(v0[:len(P0)] if len(P0) <= len(v0) else v0)[0]
            val0 = val0[val0 < len(P0)]
            s = val0[RNG(si).choice(len(val0), min(3000, len(val0)), replace=False)]
            aR = ransac_sim(P0[s], G0[s], seed=si)
            wp = apply_sim(aR[0], aR[1], aR[2], P0[s]); res = np.linalg.norm(wp - G0[s], axis=1)
            sigmas.append(float(np.median(res[aR[3]]) / scale))
            # ---- per-mover held-out cert dose-response ----
            def crop(P, G, v, c, r, sd):
                vv = v[:len(P)] if len(P) <= len(v) else v
                obj = np.where(vv & (np.linalg.norm(G[:len(P)] - c, axis=-1) <= r))[0]
                if len(obj) < 60: return None
                obj = obj[RNG(sd).choice(len(obj), min(200, len(obj)), replace=False)]
                gw = ransac_sim(P[s], G[s], seed=sd)
                return apply_sim(gw[0], gw[1], gw[2], P[obj])
            for j in range(nm):
                O0 = crop(P0, G0, v0, aabb[si, j, 0], radius[si, j], si)
                O1 = crop(P1, G1, v1, aabb[si, j, 1], radius[si, j], si + 1)
                if O0 is None or O1 is None: continue
                T = action[si, j].copy(); T[:3, 3] /= 1.0    # action already in world units
                Oh = O0[RNG(si + j).permutation(len(O0))[len(O0) // 2:]]   # held-out half
                den = chamfer(Oh, O1, seed=si) + 1e-9
                cert_true.append(chamfer(apply_sim(1, T[:3, :3], T[:3, 3], Oh), O1, seed=si) / den)
                for e in EPS:
                    Tw = perturb_T(T, e * scale, seed=si * 17 + j)
                    cert_wrong[e].append(chamfer(apply_sim(1, Tw[:3, :3], Tw[:3, 3], Oh), O1, seed=si) / den)
        except Exception as ex:
            print(f"  scene {si} skipped: {type(ex).__name__}: {str(ex)[:80]}", flush=True); continue
        if (si + 1) % 15 == 0: print(f"  {si+1}/{S} movers={len(cert_true)} sigma_med={np.median(sigmas):.4f}", flush=True)
    sigma = float(np.median(sigmas))
    curve = {f"{e:.2f}": round(auroc(cert_true, cert_wrong[e]), 3) for e in EPS}
    # eps*: interpolate eps where AUROC crosses 0.9
    es = np.array(EPS); au = np.array([auroc(cert_true, cert_wrong[e]) for e in EPS])
    epsstar = float("nan")
    for i in range(len(es) - 1):
        if au[i] < 0.9 <= au[i + 1]:
            epsstar = es[i] + (0.9 - au[i]) / (au[i + 1] - au[i] + 1e-9) * (es[i + 1] - es[i]); break
    if np.isnan(epsstar) and au[0] >= 0.9: epsstar = es[0]
    out = dict(backbone=a.backbone, n_scenes=S, n_movers=len(cert_true),
               sigma=round(sigma, 4), eps_star=round(epsstar, 4) if not np.isnan(epsstar) else None,
               kappa=round(epsstar / sigma, 2) if not np.isnan(epsstar) and sigma > 0 else None,
               auroc_curve=curve)
    print(f"\n=== ATLAS [{a.backbone}] ===", flush=True)
    print(f"  sigma (recon noise/scale) = {sigma:.4f}", flush=True)
    print(f"  AUROC vs action-error eps : {curve}", flush=True)
    print(f"  eps* (resolution)         = {out['eps_star']}   kappa=eps*/sigma = {out['kappa']}", flush=True)
    json.dump(out, open(C01 + f"/atlas_{a.backbone}.json", "w"), indent=2)
    print(f"[saved] atlas_{a.backbone}.json\n__ATLAS_DONE__", flush=True)


if __name__ == "__main__":
    main()
