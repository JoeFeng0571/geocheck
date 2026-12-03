"""S1 FEASIBILITY GATE for the W1-closing downstream rescue.

Task: place an ELONGATED block flat on the table at a TARGET YAW (position + orientation).
This is the pure centroid-blind in-place-rotation regime the paper claims is dense-3D's exclusive
domain -- unlike LiftPegUpright (tilt drops centroid height -> centroid-VISIBLE) and unlike
PlugCharger (sub-cm pegs below pi3's resolution floor + too precise for MLP-BC).

Solver uses the RIGID POSE-COMPOSITION idiom that the official plug_charger/lift_peg solvers use and
that WORKS:  place_tcp = goal_block_pose * block.pose.inv() * tcp.pose   (NOT hand-rolled quaternions,
which was the bug that gave orient_smoke.py only 25%).

GATE (pre-registered, before numbers):
  PASS if  clean success >= 0.80  AND  corrupt(yaw+90) success <= 0.10  AND  median centroid-xy gap
  between clean and corrupt final block < 0.010 m  (centroid blind to the yaw error).
  -> then the full clean/corrupt demo pool + certificate curation + paired BC is worth building.
  FAIL on clean<0.8 -> solver still unreliable, iterate. FAIL on centroid gap -> task not centroid-blind.
No BC here; no certificate here. Just: is the task feasible and centroid-blind?
"""
import os, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
import sapien, gymnasium as gym
import mani_skill.envs  # noqa
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.registration import register_env
from mani_skill.utils.building import actors
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb, get_actor_obb
from transforms3d.euler import euler2quat, quat2euler

HALF = (0.08, 0.025, 0.02)     # 3.2:1 elongated box -> yaw observable; grasp across y=0.05 width
POS_THRESH = 0.04
YAW_THRESH = 0.26              # rad ~15 deg, mod 180 (box symmetry)
TABLE_Z = HALF[2]             # resting height of block centre


def yaw_of(q):
    return quat2euler(np.asarray(q).ravel(), "sxyz")[2]

def yaw_err(y_a, y_b):        # mod 180
    d = abs(((y_a - y_b) + np.pi) % np.pi)
    return min(d, np.pi - d)


@register_env("PlaceYaw-v0", max_episode_steps=100)
class PlaceYawEnv(PickCubeEnv):
    goal_thresh = POS_THRESH

    def _load_scene(self, options):
        super()._load_scene(options)
        self.cube = actors.build_box(self.scene, half_sizes=HALF, color=[0.85, 0.3, 0.2, 1],
                                     name="oblock", body_type="dynamic",
                                     initial_pose=sapien.Pose(p=[0, 0, HALF[2]]))

    def _initialize_episode(self, env_idx, options):
        import torch
        super()._initialize_episode(env_idx, options)
        b = len(env_idx)
        # random START yaw for the block, flat on table
        sy = (torch.rand(b) * np.pi - np.pi / 2)
        for i in range(b):
            self.cube.set_pose(sapien.Pose(p=[float(torch.rand(1) * 0.10 - 0.05),
                                              float(torch.rand(1) * 0.16 - 0.08), HALF[2]],
                                           q=euler2quat(0, 0, float(sy[i]))))
        # GOAL xy on table + a random TARGET yaw
        gx = float(torch.rand(1) * 0.14 - 0.02); gy = float(torch.rand(1) * 0.20 - 0.10)
        self.goal_xy = np.array([gx, gy])
        self.goal_yaw = float(torch.rand(1) * np.pi - np.pi / 2)
        self.goal_site.set_pose(sapien.Pose(p=[gx, gy, TABLE_Z]))

    def evaluate(self):
        import torch
        info = super().evaluate()          # provides is_grasped/is_obj_placed/is_robot_static (needed by _get_obs_extra)
        if not hasattr(self, "goal_xy"):
            return info
        p = self.cube.pose.p[0].cpu().numpy()
        yb = yaw_of(self.cube.pose.q[0].cpu().numpy())
        pos_err = float(np.linalg.norm(p[:2] - self.goal_xy))
        ye = yaw_err(yb, self.goal_yaw)
        succ = (pos_err <= POS_THRESH) and (ye <= YAW_THRESH)
        info["success"] = torch.tensor([succ], device=self.device)
        info["pos_err"] = pos_err; info["yaw_err"] = ye
        info["cx"] = float(p[0]); info["cy"] = float(p[1])
        return info


def solve_place(env, target_yaw, seed):
    ue = env.unwrapped
    env.reset(seed=seed)
    planner = PandaArmMotionPlanningSolver(env, debug=False, vis=False, base_pose=ue.agent.robot.pose,
                                           print_env_info=False, joint_vel_limits=0.75, joint_acc_limits=0.75)
    FINGER = 0.025
    obb = get_actor_obb(ue.cube)
    approaching = np.array([0, 0, -1])
    tc = ue.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    gi = compute_grasp_info_by_obb(obb, approaching=approaching, target_closing=tc, depth=FINGER)
    grasp_pose = ue.agent.build_grasp_pose(approaching, gi["closing"], gi["center"])
    if planner.move_to_pose_with_screw(grasp_pose * sapien.Pose([0, 0, -0.05])) == -1: planner.close(); return None
    if planner.move_to_pose_with_screw(grasp_pose) == -1: planner.close(); return None
    planner.close_gripper()
    if planner.move_to_pose_with_screw(sapien.Pose([0, 0, 0.15]) * grasp_pose) == -1: planner.close(); return None
    # RIGID pose-composition place (the idiom that works): place_tcp = goal_block * block.inv() * tcp
    rel = ue.cube.pose.sp.inv() * ue.agent.tcp.pose.sp
    goal_block = sapien.Pose(p=[float(ue.goal_xy[0]), float(ue.goal_xy[1]), TABLE_Z + 0.004],
                             q=euler2quat(0, 0, float(target_yaw)))
    place_tcp = goal_block * rel
    if planner.move_to_pose_with_screw(sapien.Pose([0, 0, 0.06]) * place_tcp) == -1: planner.close(); return None
    planner.move_to_pose_with_screw(place_tcp)
    planner.open_gripper()
    planner.move_to_pose_with_screw(sapien.Pose([0, 0, 0.08]) * place_tcp)
    planner.close()
    return ue.evaluate()


def main():
    env = gym.make("PlaceYaw-v0", num_envs=1, obs_mode="state", control_mode="pd_joint_pos")
    ue = env.unwrapped
    clean_s, corr_s, cgap = [], [], []
    for d in range(16):
        env.reset(seed=d)
        tgt = float(ue.goal_yaw)
        ev_c = solve_place(env, tgt, seed=d)
        env.reset(seed=d)
        ev_x = solve_place(env, tgt + np.pi / 2, seed=d)
        if ev_c is None or ev_x is None:
            print(f"  d={d}: plan fail (clean={ev_c is not None}, corrupt={ev_x is not None})", flush=True); continue
        clean_s.append(int(ev_c["success"].item())); corr_s.append(int(ev_x["success"].item()))
        gap = float(np.hypot(ev_c["cx"] - ev_x["cx"], ev_c["cy"] - ev_x["cy"])); cgap.append(gap)
        print(f"  d={d}: CLEAN succ={clean_s[-1]} pos={ev_c['pos_err']:.3f} yaw={ev_c['yaw_err']:.3f} | "
              f"CORR succ={corr_s[-1]} pos={ev_x['pos_err']:.3f} yaw={ev_x['yaw_err']:.3f} | cxy_gap={gap:.4f}", flush=True)
    env.close()
    cs, xs = np.mean(clean_s) if clean_s else 0, np.mean(corr_s) if corr_s else 1
    mg = float(np.median(cgap)) if cgap else 9.99
    print("\n=== PLACEYAW GATE ===")
    print(f"n_solved         {len(clean_s)}/16")
    print(f"CLEAN success    {cs:.2f}  (gate >=0.80)")
    print(f"CORRUPT success  {xs:.2f}  (gate <=0.10)")
    print(f"centroid xy gap  {mg:.4f} m median  (gate <0.010 -> centroid BLIND to yaw)")
    verdict = "PASS" if (cs >= 0.80 and xs <= 0.10 and mg < 0.010) else "FAIL"
    print(f"VERDICT: {verdict}")
    print("__PLACEYAW_GATE_DONE__", flush=True)


if __name__ == "__main__":
    main()
