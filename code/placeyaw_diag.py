"""DIAGNOSTIC: is the BC failure a DATA problem (recorded actions invalid / obs-action misaligned) or a
BC-generalization problem (covariate shift)? Decisive test = OPEN-LOOP REPLAY: generate one demo, then
reset the SAME episode and step the env with the recorded actions in order. If replay reproduces the
grasp+placement, the actions are a valid open-loop trajectory and BC just needs to match them; if replay
fails, the recording is broken.
"""
import os, numpy as np
os.environ.setdefault("MANI_SKILL_HEADLESS", "1")
import gymnasium as gym
import placeyaw_pool as PP          # env + run_demo + Rec

SEED = 1000


def main():
    env = PP.Rec(gym.make("PlaceYawPool-v0", num_envs=1, obs_mode="state", control_mode="pd_joint_pos"))
    ue = env.unwrapped
    # 1) generate a CLEAN demo at SEED, capture recorded (O, A) + solver's own evaluate
    env.reset(seed=SEED); gyaw = float(ue.goal_yaw)
    r = PP.run_demo(env, gyaw, seed=SEED)
    O, A = np.array(env.O), np.array(env.A)
    print(f"demo: solver succ={r['succ']} pos={r['pe']:.3f} yaw={r['ye']:.3f}  traj_len={len(A)}", flush=True)

    # 2) OPEN-LOOP REPLAY: reset same seed, step recorded actions in order
    env.reset(seed=SEED)
    grasped = 0
    for t in range(len(A)):
        _, _, term, trunc, _ = env.step(A[t])
        grasped = max(grasped, int(ue.agent.is_grasping(ue.cube).item()))
        if bool(term) or bool(trunc): break
    ev = ue.evaluate()
    print(f"REPLAY open-loop: succ={int(ev['success'].item())} pos={ev['pos_err']:.3f} yaw={ev['yaw_err']:.3f} "
          f"grasped_ever={grasped}", flush=True)

    # 3) obs-action alignment sanity: replay but at each step compare env's live obs to the recorded O[t]
    env.reset(seed=SEED)
    drift = []
    for t in range(len(A)):
        live = np.asarray(ue.get_obs(), np.float32).ravel()
        drift.append(float(np.linalg.norm(live - O[t])))
        env.step(A[t])
    print(f"obs replay-vs-recorded L2 drift: mean {np.mean(drift):.4f} max {np.max(drift):.4f} "
          f"(near 0 => deterministic & aligned)", flush=True)

    # 4) does BC even FIT the map? train on the test pool, compare BC(O[t]) to A[t] on this demo's own pairs
    import torch, torch.nn as nn
    D = np.load("placeyaw_pool_test.npz", allow_pickle=True)
    Op, Ap, corr, succ = D["O"], D["A"], D["corrupt"], D["succ"]
    idx = np.where((corr == 0) & (succ == 1))[0]
    X = torch.tensor(np.concatenate([Op[i] for i in idx]), dtype=torch.float32).cuda()
    Y = torch.tensor(np.concatenate([Ap[i] for i in idx]), dtype=torch.float32).cuda()
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6
    net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, Y.shape[1])).cuda()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    torch.manual_seed(0)
    for ep in range(300):
        p = torch.randperm(len(X)).cuda()
        for b in range(0, len(X), 512):
            bi = p[b:b + 512]; opt.zero_grad(); loss = ((net((X[bi] - mu) / sd) - Y[bi]) ** 2).mean(); loss.backward(); opt.step()
    with torch.no_grad():
        fit = ((net((X - mu) / sd) - Y) ** 2).mean().item()
        # per-joint train fit error (RMSE)
        rmse = (((net((X - mu) / sd) - Y) ** 2).mean(0) ** 0.5).cpu().numpy()
    print(f"BC TRAIN fit MSE={fit:.5f}  per-joint RMSE(rad)={np.round(rmse,3)}", flush=True)
    print(f"  (low fit => BC learned the map; then eval failure = covariate shift. high fit => under-fit)", flush=True)
    env.close()
    print("__DIAG_DONE__", flush=True)


if __name__ == "__main__":
    main()
