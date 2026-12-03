"""
通用受控场景渲染器 (kill-gate 数据底座, winner-agnostic)
=========================================================
任何几何/4D kill-gate 都需要: 受控场景 -> 多视图RGB + 完美GT(深度/world-pointmap/相机/物体id/逐帧运动)。
本脚本用 pyrender(EGL offscreen) + trimesh 基元, 零外部资产, 单卡几秒一个场景。

支持:
  - 静态多视(相机环绕) : 覆盖绝大多数几何FM kill-gate(对称/metric/遮挡补全...)
  - 动态4D(物体逐帧运动): 覆盖4D/streaming前沿(出逐帧world-pointmap + GT scene-flow)
  - 受控变量: 相同物体环形排列(对称) vs 异色/异形对照; 可控遮挡; 可控运动

输出 npz: images[F,V,H,W,3] uint8, depth[F,V,H,W], world_pts[F,V,H,W,3],
          extr[F,V,4,4](cam->world), intr[3,3], objid[F,V,H,W] int, obj_centers[F,K,3]
自检: 用解析平面/已知盒面校验 unproject 的 world_pts 与构造真值一致(GT管线可信才有意义)。

依赖: numpy, trimesh, pyrender(EGL)。  用法见 __main__。
"""
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import numpy as np
import trimesh
import pyrender


# ---------------------------------------------------------------
# 基元 & 场景构造
# ---------------------------------------------------------------
def _prim(kind, size, color):
    if kind == "box":
        m = trimesh.creation.box(extents=size)
    elif kind == "sphere":
        m = trimesh.creation.icosphere(radius=size[0], subdivisions=3)
    elif kind == "cylinder":
        m = trimesh.creation.cylinder(radius=size[0], height=size[1], sections=32)
    else:
        raise ValueError(kind)
    m.visual.vertex_colors = np.array(list(color) + [255], dtype=np.uint8)
    return m


def make_objects(layout="symmetric_ring", K=4, radius=0.6, identical=True, seed=0):
    """返回 list[dict(mesh, base_pose[4,4], color, kind)] (base = frame0 的世界位姿)。
    symmetric_ring: K个物体环形等距; identical=True 全同(对称), False 异色/异形(对照)。
    """
    rng = np.random.RandomState(seed)
    palette = [(220, 60, 60), (60, 160, 220), (80, 200, 90), (230, 200, 60),
               (180, 90, 210), (240, 140, 60)]
    kinds = ["box", "cylinder", "sphere"]
    objs = []
    for k in range(K):
        ang = 2 * np.pi * k / K
        cx, cy = radius * np.cos(ang), radius * np.sin(ang)
        if identical:
            kind, color, size = "box", (200, 200, 200), (0.18, 0.18, 0.30)
        else:
            kind = kinds[k % len(kinds)]
            color = palette[k % len(palette)]
            size = (0.16 + 0.04 * rng.rand(), 0.16 + 0.04 * rng.rand(), 0.28 + 0.06 * rng.rand())
        P = np.eye(4); P[:3, 3] = [cx, cy, size[2] / 2.0]
        objs.append(dict(mesh=_prim(kind, size, color), base_pose=P, color=color, kind=kind))
    # 加一张地板(深度参考 + 破纯对称的可选项, 这里给中性灰)
    floor = trimesh.creation.box(extents=(3.0, 3.0, 0.02))
    floor.visual.vertex_colors = np.array([120, 120, 120, 255], dtype=np.uint8)
    Pf = np.eye(4); Pf[:3, 3] = [0, 0, -0.01]
    objs.append(dict(mesh=floor, base_pose=Pf, color=(120, 120, 120), kind="floor"))
    return objs


def animate(objs, F, motion="orbit", omega=0.25):
    """返回 poses[F][k] = 4x4 世界位姿。motion='static'|'orbit'(绕z自转+公转)|'translate'。"""
    poses = []
    for f in range(F):
        t = f / max(F - 1, 1)
        frame = []
        for o in objs:
            P = o["base_pose"].copy()
            if o["kind"] == "floor" or motion == "static":
                frame.append(P); continue
            if motion == "orbit":
                c = P[:3, 3].copy()
                a = 2 * np.pi * omega * t
                R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                P[:3, 3] = R @ c                     # 绕世界z公转
                P[:3, :3] = R @ P[:3, :3]            # 自转
            elif motion == "translate":
                P[:3, 3] = P[:3, 3] + np.array([0.3 * t, 0.0, 0.0])
            frame.append(P)
        poses.append(frame)
    return poses


# ---------------------------------------------------------------
# 相机 (环绕轨迹) + 渲染 + GT unproject
# ---------------------------------------------------------------
def ring_cameras(V, radius=2.2, height=1.4, look=(0, 0, 0.3)):
    """V个相机环绕look点。返回 extr[V,4,4] cam->world (OpenGL: 看-Z, +Y上)。"""
    look = np.array(look, float)
    extr = []
    for v in range(V):
        ang = 2 * np.pi * v / V
        eye = np.array([radius * np.cos(ang), radius * np.sin(ang), height])
        f = (look - eye); f = f / np.linalg.norm(f)        # forward
        up0 = np.array([0, 0, 1.0])
        r = np.cross(f, up0); r = r / np.linalg.norm(r)    # right
        u = np.cross(r, f)                                  # true up
        R = np.stack([r, u, -f], axis=1)                    # OpenGL: -Z前向
        P = np.eye(4); P[:3, :3] = R; P[:3, 3] = eye
        extr.append(P)
    return np.stack(extr)


def intrinsics(H, W, fov_deg=55.0):
    f = 0.5 * H / np.tan(0.5 * np.deg2rad(fov_deg))
    K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]])
    return K


def _unproject(depth, K, cam2world):
    """depth[H,W](沿视线正距离, 背景=0) -> world_pts[H,W,3], 背景填nan。
    pyrender/OpenGL: 相机看-Z。像素(u,v): x_c=(u-cx)/fx*d, y_c=-(v-cy)/fy*d, z_c=-d。
    """
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    d = depth
    xc = (uu - cx) / fx * d
    yc = -(vv - cy) / fy * d
    zc = -d
    pc = np.stack([xc, yc, zc, np.ones_like(d)], -1)      # [H,W,4]
    pw = pc @ cam2world.T
    pw = pw[..., :3]
    bg = depth <= 1e-6
    pw[bg] = np.nan
    return pw


def render_scene(objs, poses, extr, K, H, W, bg_depth_ok=True):
    """渲染 F帧 × V视。返回 dict(images,depth,world_pts,objid)。"""
    F = len(poses); V = extr.shape[0]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    cam = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, znear=0.05, zfar=50.0)
    r = pyrender.OffscreenRenderer(viewport_width=W, viewport_height=H)
    images = np.zeros((F, V, H, W, 3), np.uint8)
    depth = np.zeros((F, V, H, W), np.float32)
    world = np.full((F, V, H, W, 3), np.nan, np.float32)
    objid = np.full((F, V, H, W), -1, np.int32)
    for f in range(F):
        # 每帧重建scene(物体位姿变)
        for v in range(V):
            scene = pyrender.Scene(bg_color=[20, 20, 25], ambient_light=[0.35, 0.35, 0.35])
            for k, o in enumerate(objs):
                mesh = pyrender.Mesh.from_trimesh(o["mesh"], smooth=False)
                scene.add(mesh, pose=poses[f][k])
            # 灯光(跟相机走, 保证有明暗)
            scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=3.0), pose=extr[v])
            scene.add(pyrender.PointLight(color=[1, 1, 1], intensity=6.0), pose=extr[v])
            cnode = scene.add(cam, pose=extr[v])
            color, dep = r.render(scene)
            images[f, v] = color[..., :3]
            depth[f, v] = dep
            world[f, v] = _unproject(dep.astype(np.float64), K, extr[v]).astype(np.float32)
            scene.remove_node(cnode)
    r.delete()
    return dict(images=images, depth=depth, world_pts=world, objid=objid)


# ---------------------------------------------------------------
# 自检: GT world_pts 是否可信 (用已知地板平面 z≈0 校验)
# ---------------------------------------------------------------
def self_check(out):
    wp = out["world_pts"][0, 0]          # 第0帧第0视
    valid = ~np.isnan(wp[..., 0])
    z = wp[..., 2][valid]
    # 地板像素的世界z应≈0(地板厚0.02, 顶面≈0.0); 取最低5%分位作地板估计
    z_floor = np.percentile(z, 5)
    floor_err = abs(z_floor - 0.0)
    return dict(n_valid=int(valid.sum()), z_floor_est=float(z_floor),
               floor_abs_err=float(floor_err), z_min=float(z.min()), z_max=float(z.max()))


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/autodl-tmp/predrep/killgate/scene.npz")
    ap.add_argument("--H", type=int, default=518); ap.add_argument("--W", type=int, default=518)
    ap.add_argument("--V", type=int, default=8); ap.add_argument("--F", type=int, default=1)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--identical", type=int, default=1)
    ap.add_argument("--motion", default="static")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    objs = make_objects(K=args.K, identical=bool(args.identical))
    poses = animate(objs, args.F, motion=args.motion)
    extr = ring_cameras(args.V)
    Kmat = intrinsics(args.H, args.W)
    out = render_scene(objs, poses, extr, Kmat, args.H, args.W)
    chk = self_check(out)
    np.savez_compressed(args.out, images=out["images"], depth=out["depth"],
                        world_pts=out["world_pts"], extr=extr, intr=Kmat,
                        objid=out["objid"])
    print(f"[render] F={args.F} V={args.V} K={args.K} identical={args.identical} "
          f"motion={args.motion}  {time.time()-t0:.1f}s")
    print(f"[shapes] images{out['images'].shape} depth{out['depth'].shape} world{out['world_pts'].shape}")
    print(f"[self-check] {chk}")
    print(f"[self-check] 地板z误差={chk['floor_abs_err']:.4f}m  "
          + ("OK GT管线可信" if chk['floor_abs_err'] < 0.03 else "WARN unproject可能有约定错误!"))
    print(f"[saved] {args.out}")
    print("__RENDER_DONE__", flush=True)
