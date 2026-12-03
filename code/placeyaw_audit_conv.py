"""E1 AUDIT (GPT-5.6 review, item E1): the BC trains on pd_ee_delta_pose CONVERTED trajectories, but every
success label came from the ORIGINAL pd_joint_pos recording. replay_trajectory allows failure, so a
converted demo may have a different outcome than its label -- which would invalidate the 'oracle' arms.
Zero-simulation audit: read the converted h5's stored env_states, extract the cube's final pose, recompute
success with the env's own thresholds, and compare against (a) the original label, (b) the recorded p1.
Also dumps per-demo transition counts (GPT item: demo count != sample count).
"""
import os, sys, json, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
sys.path.insert(0, "/root/autodl-tmp/predrep/c01")
import h5py
import placeyaw_pool as PP   # authoritative yaw_err / POS_THRESH / YAW_THRESH

C01 = "/root/autodl-tmp/predrep/c01"


def yaw_of_q(q):
    """yaw from wxyz quaternion (rotation of block about z)."""
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def find_cube_state(traj):
    """The manipulated block is the actor named 'oblock' (placeyaw_pool.py:40 -- the python attr self.cube
    builds name='oblock'; the actor literally named 'cube' is an unused parent-template actor that sits at
    the origin, and matching it produced a 100%-failure false alarm on the first audit run). Returns the
    final 13-vector state or None."""
    try:
        d = traj["env_states"]["actors"]["oblock"][:]
    except KeyError:
        return None, "no env_states/actors/oblock: " + ",".join(traj.keys())
    return d[-1], "oblock"


def audit(tag):
    L = np.load(f"{C01}/placeyaw_labels_{tag}.npz")
    corr, succ, planfail = L["corrupt"], L["succ"], L["planfail"]   # succ: -1 sentinel on planfail
    p1, goal = L["p1"], L["goal"]
    path = f"{C01}/pyrec_{tag}/pyrec_{tag}.state.pd_ee_delta_pose.physx_cpu.h5"
    f = h5py.File(path, "r")
    ks = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
    ids = np.array([int(k.split("_")[1]) for k in ks])
    n = len(succ)
    conv_succ = np.full(n, -1); pos_err = np.full(n, np.nan); yaw_e = np.full(n, np.nan)
    drift_pos = np.full(n, np.nan); drift_yaw = np.full(n, np.nan); ntrans = np.zeros(n, int)
    fail_reason = {}
    h5succ = np.full(n, -1)     # the h5's own per-step success (env.evaluate() during conversion replay)
    for k, i in zip(ks, ids):
        traj = f[k]
        ntrans[i] = len(traj["actions"])
        if "success" in traj:
            h5succ[i] = int(np.asarray(traj["success"][-1]).item())
        st, info = find_cube_state(traj)
        if st is None:
            fail_reason[int(i)] = info; continue
        pos = st[:3]; q = st[3:7]
        yaw = yaw_of_q(q)
        pe = float(np.linalg.norm(pos[:2] - goal[i, :2]))
        ye = float(PP.yaw_err(yaw, float(goal[i, 2])))
        pos_err[i] = pe; yaw_e[i] = ye
        conv_succ[i] = int((pe <= PP.POS_THRESH) and (ye <= PP.YAW_THRESH))
        # conversion fidelity vs the ORIGINAL recording's achieved pose p1
        yaw_orig = float(np.arctan2(p1[i][1, 0], p1[i][0, 0]))
        drift_pos[i] = float(np.linalg.norm(pos[:2] - p1[i][:2, 3]))
        drift_yaw[i] = float(PP.yaw_err(yaw, yaw_orig))
    f.close()
    if fail_reason:
        # structure problem -> dump ONE tree and stop rather than half-audit
        i0 = sorted(fail_reason)[0]
        print(f"[{tag}] STRUCTURE PROBLEM on {len(fail_reason)} trajs, e.g. traj {i0}: {fail_reason[i0]}")
        with h5py.File(path, "r") as f:
            def walk(name, obj):
                print("   ", name, getattr(obj, "shape", "(group)"))
            f[ks[0]].visititems(walk)
        return None

    valid = planfail == 0
    lab = succ.copy()
    # h5succ (env's own evaluate during the conversion replay) is AUTHORITATIVE; the offline pose decode
    # (conv_succ) is the cross-check. Disagreement between the two flags a decoding bug, not a data issue.
    flip_sf = valid & (lab == 1) & (h5succ == 0)      # labelled success -> converted FAILURE
    flip_fs = valid & (lab == 0) & (h5succ == 1)
    decode_disagree = valid & (h5succ >= 0) & (conv_succ >= 0) & (h5succ != conv_succ)
    out = dict(tag=tag, n_pool=int(n), n_valid=int(valid.sum()),
               n_label_succ=int((valid & (lab == 1)).sum()),
               n_conv_succ_h5=int((valid & (h5succ == 1)).sum()),
               n_conv_succ_offline=int((valid & (conv_succ == 1)).sum()),
               n_decode_disagree=int(decode_disagree.sum()),
               n_flip_succ_to_fail=int(flip_sf.sum()), n_flip_fail_to_succ=int(flip_fs.sum()),
               flip_sf_idx=np.where(flip_sf)[0].tolist(), flip_fs_idx=np.where(flip_fs)[0].tolist(),
               drift_pos_med=float(np.nanmedian(drift_pos[valid])),
               drift_pos_p95=float(np.nanpercentile(drift_pos[valid], 95)),
               drift_yaw_med_deg=float(np.rad2deg(np.nanmedian(drift_yaw[valid]))),
               drift_yaw_p95_deg=float(np.rad2deg(np.nanpercentile(drift_yaw[valid], 95))),
               ntrans_by_cell={})
    # transition-count balance per (label x conv outcome) cell + the grade arms' totals
    cells = {"clean_success": (corr == 0) & (lab == 1), "corrupt_success": (corr == 1) & (lab == 1),
             "corrupt_fail": (corr == 1) & (lab == 0)}
    for nm, m in cells.items():
        mm = m & valid
        if mm.any():
            out["ntrans_by_cell"][nm] = dict(n=int(mm.sum()), total=int(ntrans[mm].sum()),
                                             mean=float(ntrans[mm].mean()))
    np.savez(f"{C01}/placeyaw_audit_{tag}.npz", conv_succ=conv_succ, h5succ=h5succ, pos_err=pos_err,
             yaw_err=yaw_e, drift_pos=drift_pos, drift_yaw=drift_yaw, ntrans=ntrans)
    json.dump(out, open(f"{C01}/placeyaw_audit_{tag}.json", "w"), indent=2)
    print(f"\n=== AUDIT {tag} ===")
    print(f"  valid {out['n_valid']}  label_succ {out['n_label_succ']}  conv_succ(h5) {out['n_conv_succ_h5']} "
          f" conv_succ(offline) {out['n_conv_succ_offline']}  decode_disagree {out['n_decode_disagree']}")
    print(f"  FLIPS (label vs h5) succ->fail {out['n_flip_succ_to_fail']}  fail->succ {out['n_flip_fail_to_succ']}")
    print(f"  conversion drift vs p1: pos med {out['drift_pos_med']:.4f} p95 {out['drift_pos_p95']:.4f} | "
          f"yaw med {out['drift_yaw_med_deg']:.1f} p95 {out['drift_yaw_p95_deg']:.1f} deg")
    for nm, d in out["ntrans_by_cell"].items():
        print(f"  ntrans {nm:16s} n={d['n']:3d} mean_len={d['mean']:.0f}")
    return out


if __name__ == "__main__":
    r1 = audit("full"); r2 = audit("grade")
    if r1 and r2: print("\n__AUDIT_DONE__", flush=True)
