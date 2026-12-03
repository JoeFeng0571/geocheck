"""Stage-1 of Option B (ee-delta): generate place-at-yaw demos with ManiSkill's RecordEpisode wrapper so
they can be CONVERTED to pd_ee_delta_pose control by replay_trajectory. Demos are produced by the MP
solver (which requires pd_joint_pos); RecordEpisode saves obs+actions+env_states to .h5/.json. A sidecar
placeyaw_labels_<tag>.npz stores per-episode (corrupt, succ, p0, p1, goal) in episode order so the BC
curation can label the converted trajectories.
"""
import os, sys, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
import sapien, gymnasium as gym
import placeyaw_pool as PP          # registers PlaceYawPool-v0, provides HALF/TABLE_Z + helpers
from mani_skill.utils.wrappers.record import RecordEpisode
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb, get_actor_obb
from transforms3d.euler import euler2quat

HALF, TABLE_Z = PP.HALF, PP.TABLE_Z
TAG = os.environ.get("PY_TAG", "test")
N_CLEAN = int(os.environ.get("PY_NCLEAN", 20)); N_CORR = int(os.environ.get("PY_NCORR", 4))
MAX_TRIES = int(os.environ.get("PY_NTRIES", 60))
OUTDIR = "/root/autodl-tmp/predrep/c01/pyrec_" + TAG


def solve(env, target_yaw):
    """MP pick + rigid-pose-composition place at target_yaw. Returns evaluate() or None on plan fail.
    env must already be reset. Steps the (RecordEpisode-wrapped) env so every step is logged."""
    ue = env.unwrapped
    pl = PandaArmMotionPlanningSolver(env, debug=False, vis=False, base_pose=ue.agent.robot.pose,
                                      print_env_info=False, joint_vel_limits=0.75, joint_acc_limits=0.75)
    FINGER = 0.025
    obb = get_actor_obb(ue.cube); appr = np.array([0, 0, -1])
    tc = ue.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    gi = compute_grasp_info_by_obb(obb, approaching=appr, target_closing=tc, depth=FINGER)
    gp = ue.agent.build_grasp_pose(appr, gi["closing"], gi["center"])
    p0 = ue.cube.pose.sp.to_transformation_matrix().copy()
    if pl.move_to_pose_with_screw(gp * sapien.Pose([0, 0, -0.05])) == -1: pl.close(); return None, p0
    if pl.move_to_pose_with_screw(gp) == -1: pl.close(); return None, p0
    pl.close_gripper()
    if pl.move_to_pose_with_screw(sapien.Pose([0, 0, 0.15]) * gp) == -1: pl.close(); return None, p0
    rel = ue.cube.pose.sp.inv() * ue.agent.tcp.pose.sp
    gb = sapien.Pose(p=[float(ue.goal_xy[0]), float(ue.goal_xy[1]), TABLE_Z + 0.004], q=euler2quat(0, 0, float(target_yaw)))
    ptcp = gb * rel
    if pl.move_to_pose_with_screw(sapien.Pose([0, 0, 0.06]) * ptcp) == -1: pl.close(); return None, p0
    pl.move_to_pose_with_screw(ptcp); pl.open_gripper()
    pl.move_to_pose_with_screw(sapien.Pose([0, 0, 0.08]) * ptcp)
    pl.close()
    return ue.evaluate(), p0


def main():
    base = gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state", control_mode="pd_joint_pos",
                    reward_mode="sparse")
    env = RecordEpisode(base, output_dir=OUTDIR, trajectory_name="pyrec_" + TAG, save_video=False,
                        save_trajectory=True, save_on_reset=True)
    labels = []; nc = nx = 0; rng = np.random.RandomState(0)
    for t in range(MAX_TRIES):
        if nc >= N_CLEAN and nx >= N_CORR: break
        seed = 1000 + t
        env.reset(seed=seed); ue = env.unwrapped; gyaw = float(ue.goal_yaw)
        make_corr = (nx < N_CORR) and (nc >= N_CLEAN or (t % 4 == 3))
        # Corruption dose. The default 50-130deg sits entirely outside the 15deg success tolerance, so no
        # corrupt demo can succeed and label==outcome identically -- which makes "does the cert read outcome
        # or provenance?" UNIDENTIFIABLE. Set PY_DOSE_LO/HI to straddle the tolerance (e.g. 2,60) to populate
        # the corrupt-but-SUCCEEDED cell, where the two hypotheses predict opposite cert scores.
        dlo = float(os.environ.get("PY_DOSE_LO", 50)); dhi = float(os.environ.get("PY_DOSE_HI", 130))
        tgt = gyaw + (np.deg2rad(rng.uniform(dlo, dhi)) * (1 if rng.rand() > 0.5 else -1)) if make_corr else gyaw
        dose = float(np.rad2deg(np.abs(np.arctan2(np.sin(tgt - gyaw), np.cos(tgt - gyaw)))))  # applied |yaw| offset
        ev, p0 = solve(env, tgt)
        if ev is None:
            # a failed plan still logged a partial episode; mark it to be dropped
            labels.append(dict(corrupt=int(make_corr), succ=-1, planfail=1, dose=dose,
                               p0=p0, p1=p0, gx=float(ue.goal_xy[0]), gy=float(ue.goal_xy[1]), gyaw=gyaw))
            continue
        p1 = ue.cube.pose.sp.to_transformation_matrix().copy()
        labels.append(dict(corrupt=int(make_corr), succ=int(ev["success"].item()), planfail=0, dose=dose,
                           p0=p0, p1=p1, gx=float(ue.goal_xy[0]), gy=float(ue.goal_xy[1]), gyaw=gyaw))
        if make_corr: nx += 1
        else: nc += 1
        if len(labels) % 10 == 0:
            print(f"  t={t} eps={len(labels)} clean={nc} corr={nx}", flush=True)
    env.reset()          # flush the final episode
    env.close()
    L = labels
    np.savez("/root/autodl-tmp/predrep/c01/placeyaw_labels_" + TAG + ".npz",
             corrupt=np.array([d["corrupt"] for d in L]), succ=np.array([d["succ"] for d in L]),
             planfail=np.array([d["planfail"] for d in L]), dose=np.array([d["dose"] for d in L]),
             p0=np.array([d["p0"] for d in L]), p1=np.array([d["p1"] for d in L]),
             goal=np.array([[d["gx"], d["gy"], d["gyaw"]] for d in L]))
    ok = [d for d in L if d["planfail"] == 0]
    cs = sum(1 for d in ok if d["corrupt"] and d["succ"] == 1)
    cf = sum(1 for d in ok if not d["corrupt"] and d["succ"] == 0)
    print(f"\nRECORDED {len(L)} episodes -> {OUTDIR}  (clean {nc}, corrupt {nx}, planfails {sum(d['planfail'] for d in L)})")
    print(f"OFF-DIAGONAL (needed for the four-cell): corrupt_SUCCESS={cs}  clean_FAIL={cf}  "
          f"-> {'identifiable' if cs + cf >= 8 else 'STILL DEGENERATE'}")
    print("__RECORD_DONE__", flush=True)


if __name__ == "__main__":
    main()
