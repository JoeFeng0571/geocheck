"""Stage-2 of Option B: convert the recorded pd_joint_pos demos to pd_ee_delta_pose actions via ManiSkill
replay_trajectory (from_pd_joint_pos_to_ee). Runs IN-PROCESS (physx_cpu + num_envs=1) so the custom env
registered by importing placeyaw_pool is available to gym.make. Output: a new
pyrec_<tag>.state.pd_ee_delta_pose.physx_cpu.h5 with 7-D ee-delta actions the same episodes/order."""
import os
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
import placeyaw_pool  # noqa  registers PlaceYawPool-v0 for gym.make in replay
from mani_skill.trajectory.replay_trajectory import main, Args

TAG = os.environ.get("PY_TAG", "test")
P = f"/root/autodl-tmp/predrep/c01/pyrec_{TAG}/pyrec_{TAG}.h5"
args = Args(traj_path=P, sim_backend="physx_cpu", obs_mode="state",
            target_control_mode="pd_ee_delta_pose", save_traj=True, allow_failure=True, num_envs=1)
main(args)
print("__CONVERT_DONE__", flush=True)
