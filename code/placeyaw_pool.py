"""S2: demo POOL for the W1-closing rotation rescue. Place an elongated block flat at a TARGET YAW.
Generates CLEAN demos (place at goal yaw) and CORRUPT demos (place at goal_yaw + Delta, Delta in
[50,130] deg either sign -> wrong yaw, centroid preserved). Records full (state-obs, action) trajectory
for BC, success label, corrupt flag, and the block start/final SE3 poses + goal (for the certificate
and the centroid-to-goal baseline).

obs (state mode) is extended with the GOAL encoding [gx, gy, cos(goal_yaw), sin(goal_yaw)] so a BC
policy can condition on the target orientation; corrupt demos carry the SAME true goal encoding but a
wrong execution -> they teach a wrong obs->action map. Saved to placeyaw_pool.npz.
"""
import os, sys, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
import torch, sapien, gymnasium as gym
import mani_skill.envs  # noqa
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.registration import register_env
from mani_skill.utils.building import actors
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb, get_actor_obb
from transforms3d.euler import euler2quat, quat2euler

HALF = (0.08, 0.025, 0.02); POS_THRESH = 0.04; YAW_THRESH = 0.26; TABLE_Z = HALF[2]
N_CLEAN = int(os.environ.get("PY_NCLEAN", 110)); N_CORR = int(os.environ.get("PY_NCORR", 110))
MAX_TRIES = int(os.environ.get("PY_NTRIES", 420))
OUT = os.environ.get("PY_OUT", "placeyaw_pool.npz")


def yaw_of(q): return quat2euler(np.asarray(q).ravel(), "sxyz")[2]
def yaw_err(a, b):
    d = abs(((a - b) + np.pi) % np.pi); return min(d, np.pi - d)


@register_env("PlaceYawPool-v0", max_episode_steps=200)
class PlaceYawEnv(PickCubeEnv):
    goal_thresh = POS_THRESH

    def _load_scene(self, options):
        super()._load_scene(options)
        self.cube = actors.build_box(self.scene, half_sizes=HALF, color=[0.85, 0.3, 0.2, 1],
                                     name="oblock", body_type="dynamic",
                                     initial_pose=sapien.Pose(p=[0, 0, HALF[2]]))

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        # CANONICAL fixed start pose (block at origin, yaw=0). A memoryless MLP-BC cannot learn to grasp a
        # block at a RANDOM yaw from ~100 demos (grasp=0.00 in the diagnostic); with a fixed start the
        # reach+grasp phase is identical across demos and learnable, isolating the ORIENT-AND-PLACE where
        # the yaw curation signal lives. Only the GOAL (xy + yaw) varies. Start-pose generality is a
        # documented scope choice, not a claim.
        self.cube.set_pose(sapien.Pose(p=[0.0, 0.0, HALF[2]], q=euler2quat(0, 0, 0.0)))
        gx = float(torch.rand(1) * 0.14 - 0.02); gy = float(torch.rand(1) * 0.20 - 0.10)
        self.goal_xy = np.array([gx, gy]); self.goal_yaw = float(torch.rand(1) * np.pi - np.pi / 2)
        self.goal_site.set_pose(sapien.Pose(p=[gx, gy, TABLE_Z]))

    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        if hasattr(self, "goal_xy"):
            g = torch.tensor([self.goal_xy[0], self.goal_xy[1], np.cos(self.goal_yaw), np.sin(self.goal_yaw)],
                             dtype=torch.float32, device=self.device)[None]
        else:
            g = torch.zeros((1, 4), dtype=torch.float32, device=self.device)
        obs["goal_enc"] = g
        return obs

    def evaluate(self):
        info = super().evaluate()
        if not hasattr(self, "goal_xy"): return info
        p = self.cube.pose.p[0].cpu().numpy(); yb = yaw_of(self.cube.pose.q[0].cpu().numpy())
        pe = float(np.linalg.norm(p[:2] - self.goal_xy)); ye = yaw_err(yb, self.goal_yaw)
        info["success"] = torch.tensor([(pe <= POS_THRESH) and (ye <= YAW_THRESH)], device=self.device)
        info["pos_err"] = pe; info["yaw_err"] = ye
        return info


class Rec(gym.Wrapper):
    def reset(self, **kw):
        self.O, self.A = [], []; return super().reset(**kw)
    def step(self, a):
        self.O.append(np.asarray(self.unwrapped.get_obs(), dtype=np.float32).ravel().copy())
        self.A.append(np.asarray(a, dtype=np.float32).ravel().copy())
        return super().step(a)


def run_demo(env, target_yaw, seed):
    ue = env.unwrapped
    env.reset(seed=seed)
    pl = PandaArmMotionPlanningSolver(env, debug=False, vis=False, base_pose=ue.agent.robot.pose,
                                      print_env_info=False, joint_vel_limits=0.75, joint_acc_limits=0.75)
    FINGER = 0.025
    obb = get_actor_obb(ue.cube); appr = np.array([0, 0, -1])
    tc = ue.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    gi = compute_grasp_info_by_obb(obb, approaching=appr, target_closing=tc, depth=FINGER)
    gp = ue.agent.build_grasp_pose(appr, gi["closing"], gi["center"])
    p0 = ue.cube.pose.sp.to_transformation_matrix().copy()
    if pl.move_to_pose_with_screw(gp * sapien.Pose([0, 0, -0.05])) == -1: pl.close(); return None
    if pl.move_to_pose_with_screw(gp) == -1: pl.close(); return None
    pl.close_gripper()
    if pl.move_to_pose_with_screw(sapien.Pose([0, 0, 0.15]) * gp) == -1: pl.close(); return None
    rel = ue.cube.pose.sp.inv() * ue.agent.tcp.pose.sp
    gb = sapien.Pose(p=[float(ue.goal_xy[0]), float(ue.goal_xy[1]), TABLE_Z + 0.004], q=euler2quat(0, 0, float(target_yaw)))
    ptcp = gb * rel
    if pl.move_to_pose_with_screw(sapien.Pose([0, 0, 0.06]) * ptcp) == -1: pl.close(); return None
    pl.move_to_pose_with_screw(ptcp); pl.open_gripper()
    pl.move_to_pose_with_screw(sapien.Pose([0, 0, 0.08]) * ptcp)
    pl.close()
    ev = ue.evaluate()
    p1 = ue.cube.pose.sp.to_transformation_matrix().copy()
    return dict(O=np.array(env.O), A=np.array(env.A), succ=int(ev["success"].item()),
                pe=ev["pos_err"], ye=ev["yaw_err"], p0=p0, p1=p1,
                gx=float(ue.goal_xy[0]), gy=float(ue.goal_xy[1]), gyaw=float(ue.goal_yaw))


def main():
    env = Rec(gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state", control_mode="pd_joint_pos"))
    demos = []; nc = nx = 0; rng = np.random.RandomState(0)
    for t in range(MAX_TRIES):
        if nc >= N_CLEAN and nx >= N_CORR: break
        seed = 1000 + t
        env.reset(seed=seed); ue = env.unwrapped; gyaw = float(ue.goal_yaw)
        make_corr = (nx < N_CORR) and (nc >= N_CLEAN or (t % 2 == 1))
        if make_corr:
            d = np.deg2rad(rng.uniform(50, 130)) * (1 if rng.rand() > 0.5 else -1)
            r = run_demo(env, gyaw + d, seed)
            if r is None: continue
            r["corrupt"] = 1; r["delta"] = float(d); nx += 1
        else:
            r = run_demo(env, gyaw, seed)
            if r is None: continue
            r["corrupt"] = 0; r["delta"] = 0.0; nc += 1
        demos.append(r)
        if len(demos) % 20 == 0:
            cl = [x for x in demos if x["corrupt"] == 0]; co = [x for x in demos if x["corrupt"] == 1]
            print(f"  t={t} demos={len(demos)} clean={len(cl)}(succ {np.mean([x['succ'] for x in cl]):.2f}) "
                  f"corr={len(co)}(succ {np.mean([x['succ'] for x in co]):.2f})", flush=True)
    env.close()
    # pack (object arrays for ragged trajectories)
    O = np.empty(len(demos), object); A = np.empty(len(demos), object)
    for i, d in enumerate(demos): O[i] = d["O"]; A[i] = d["A"]
    succ = np.array([d["succ"] for d in demos]); corr = np.array([d["corrupt"] for d in demos])
    p0 = np.array([d["p0"] for d in demos]); p1 = np.array([d["p1"] for d in demos])
    goal = np.array([[d["gx"], d["gy"], d["gyaw"]] for d in demos])
    delta = np.array([d["delta"] for d in demos])
    ye = np.array([d["ye"] for d in demos]); pe = np.array([d["pe"] for d in demos])
    np.savez(os.path.join(os.path.dirname(__file__), OUT),
             O=O, A=A, succ=succ, corrupt=corr, p0=p0, p1=p1, goal=goal, delta=delta, yaw_err=ye, pos_err=pe,
             obs_dim=int(O[0].shape[1]), act_dim=int(A[0].shape[1]))
    cl = succ[corr == 0]; co = succ[corr == 1]
    # centroid-to-goal for both (blindness check)
    cg = np.linalg.norm(p1[:, :2, 3] - goal[:, :2], axis=1)
    print("\n=== POOL ===")
    print(f"total {len(demos)}  clean {int((corr==0).sum())} (succ {cl.mean():.2f})  corrupt {int((corr==1).sum())} (succ {co.mean():.2f})")
    print(f"centroid-to-goal  clean {cg[corr==0].mean():.4f}  corrupt {cg[corr==1].mean():.4f}  (blind if ~equal)")
    print(f"corrupt yaw_err mean {ye[corr==1].mean():.3f} rad  (clearly wrong if >>{YAW_THRESH})")
    print(f"obs_dim {O[0].shape[1]}  act_dim {A[0].shape[1]}  traj_len~{O[0].shape[0]}")
    print("__POOL_DONE__", flush=True)


if __name__ == "__main__":
    main()
