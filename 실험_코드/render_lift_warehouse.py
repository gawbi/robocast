"""창고 환경 안에서 Franka 큐브 들기 실험 장면을 렌더링한다 (제안서 PDF 삽입용).

실험 자체는 delay_sweep.py 와 같다(지연 주입, 청크 정책의 믿는 지연). 달라지는 것은 배경뿐이다.
NVIDIA Isaac Sim 의 Simple_Warehouse 환경을 로봇 주변에 놓고, 여러 카메라 위치에서 같은 순간을 찍는다.
환경 1개, 지정한 시드의 첫 에피소드를 그대로 찍는다(여러 번 찍어 고르지 않는다).

실행 예:
  OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab_ws/venv/bin/python -u render_lift_warehouse.py \
      --policy results/policy/policy.pt --headless --delay 2 --out_dir results/frames_wh/d2_none
"""
import argparse
import os
from collections import deque

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaac-Lift-Cube-Franka-Play-v0")
p.add_argument("--policy", required=True)
p.add_argument("--delay", type=int, default=0, help="지연(제어 스텝 수, 1스텝=20ms)")
p.add_argument("--chunk_H", type=int, default=0, help="액션 청크 정책이면 청크 길이")
p.add_argument("--assume", default="true", help="청크 정책에서 로봇이 믿는 지연: true=실제와 같음, 0=모름, 정수=그 값")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, nargs="+", default=[0, 15, 25, 35, 50, 75, 100, 150, 200, 249], help="찍을 제어 스텝")
p.add_argument("--cams", nargs="+", default=["wide", "close"])
p.add_argument("--warehouse", default="Environments/Simple_Warehouse/warehouse_multiple_shelves.usd")
p.add_argument("--wh_pos", type=float, nargs=3, default=[-2.5, -4.0, -1.045],
               help="창고 원점 위치 (로봇 받침대 기준). 기본값이면 로봇이 가운데 선반 줄에서 2.5m 떨어진 통로에 선다")
p.add_argument("--props", nargs="*", default=[], help="배경 소품: 이름:x:y:yaw도 (이름은 PROPS 참고). 물리 스텝 전의 정지 장면용")
p.add_argument("--wh_yaw", type=float, default=0.0, help="창고 회전(도)")
p.add_argument("--dome", type=float, default=600.0, help="기본 돔 조명 세기 (원래 3000)")
p.add_argument("--res", type=int, nargs=2, default=[1920, 1080])
p.add_argument("--settle", type=int, default=6, help="카메라를 옮긴 뒤 한 장 찍기 전에 렌더를 반복하는 횟수")
p.add_argument("--thresh", type=float, default=0.02)
p.add_argument("--inspect", action="store_true", help="창고 구성 요소의 위치 범위를 출력한다")
p.add_argument("--out_dir", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

# 카메라 위치 (눈, 바라보는 점). 좌표는 로봇 받침대 기준이고 탁자 윗면이 z=0 이다.
CAMS = {
    "wide": ((2.30, -1.90, 0.95), (0.40, 0.00, 0.15)),
    "close": ((1.20, -0.80, 0.42), (0.48, 0.00, 0.14)),
    "low": ((1.55, 1.25, 0.20), (0.30, 0.00, 0.32)),
    "side": ((0.45, -1.90, 0.45), (0.45, 0.00, 0.20)),
    "top": ((0.45, 0.00, 2.60), (0.45, 0.001, 0.00)),
    "close2": ((1.38, -0.98, 0.58), (0.45, 0.00, 0.22)),
    "hero": ((1.75, -1.35, 0.30), (0.30, 0.05, 0.42)),
    "aisle": ((3.6, -5.5, 1.5), (-0.5, 4.0, 0.3)),
    "aisle2": ((4.5, 9.5, 2.2), (-1.0, 2.0, 0.0)),
    "heroP": ((2.05, -1.55, 0.25), (0.30, 0.05, 0.62)),
    "mobile": ((1.6, 1.6, 1.1), (-1.3, 3.6, 0.5)),
    "humanoid": ((4.9, 7.6, 1.25), (2.6, 4.8, 0.0)),
}

# 배경 소품 (USD 경로, 원점의 바닥 위 높이)
PROPS = {
    "ridgeback": ("Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd", 0.0),
    "iwhub": ("Robots/Idealworks/iwhub/iw_hub.usd", 0.0),
    "forklift": ("Props/Forklift/forklift.usd", 0.0),
    "carter": ("Robots/NVIDIA/NovaCarter/nova_carter.usd", 0.0),
    "h1": ("Robots/Unitree/H1/h1.usd", 1.05),
    "spot": ("Robots/BostonDynamics/spot/spot.usd", 0.55),
}

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
env_cfg.seed = args.seed
env_cfg.viewer.origin_type = "world"
env_cfg.viewer.eye, env_cfg.viewer.lookat = CAMS[args.cams[0]]
env_cfg.viewer.resolution = tuple(args.res)
env_cfg.commands.object_pose.debug_vis = False
half = math.radians(args.wh_yaw) / 2
env_cfg.scene.warehouse = AssetBaseCfg(
    prim_path="/World/Warehouse",
    init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(args.wh_pos), rot=(math.cos(half), 0.0, 0.0, math.sin(half))),
    spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/{args.warehouse}"),
)
for i, spec in enumerate(args.props):
    name, x, y, yaw = spec.split(":")
    usd, dz = PROPS[name]
    h = math.radians(float(yaw)) / 2
    setattr(env_cfg.scene, f"prop{i}", AssetBaseCfg(
        prim_path=f"/World/Props/p{i}_{name}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(float(x), float(y), args.wh_pos[2] + dz), rot=(math.cos(h), 0.0, 0.0, math.sin(h))),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/{usd}")))
env_cfg.scene.light.spawn.intensity = args.dome
env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
e = env.unwrapped
policy = torch.jit.load(args.policy, map_location=e.device).eval()
os.makedirs(args.out_dir, exist_ok=True)

import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

stage = omni.usd.get_context().get_stage()
gp = stage.GetPrimAtPath("/World/GroundPlane")
if gp.IsValid():
    UsdGeom.Imageable(gp).MakeInvisible()  # 격자 바닥은 숨기고 창고 바닥을 보이게 한다 (충돌은 그대로)
if args.inspect:
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    wh = stage.GetPrimAtPath("/World/Warehouse")
    r = cache.ComputeWorldBound(wh).ComputeAlignedRange()
    print("[INSPECT] warehouse range min", [round(v, 2) for v in r.GetMin()], "max", [round(v, 2) for v in r.GetMax()], flush=True)
    kids = list(wh.GetChildren())
    while len(kids) == 1:
        kids = list(kids[0].GetChildren())
    import re
    groups = {}
    for c in kids:
        key = re.sub(r"[_\d]+$", "", c.GetName())
        try:
            r = cache.ComputeWorldBound(c).ComputeAlignedRange()
        except Exception:  # noqa: BLE001
            continue
        groups.setdefault(key, []).append((r.GetMin(), r.GetMax()))
    for key, boxes in sorted(groups.items()):
        if any(w in key for w in ("Beam", "Bracket", "Ceiling", "Wall", "Lamp", "Light", "Floor", "Pillar", "Sign", "Cable", "Pipe")):
            continue
        cen = sorted({(round((a[0] + b[0]) / 2, 1), round((a[1] + b[1]) / 2, 1), round(b[2], 1)) for a, b in boxes})
        print("[INSPECT]", key, len(boxes), "centers(x,y,top):", cen[:14], flush=True)
    app.close()
    raise SystemExit


def goal_pos_w():
    robot = e.scene["robot"]
    cmd = e.command_manager.get_command("object_pose")
    g, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, cmd[:, :3])
    return g


def shoot(tag):
    for cam in args.cams:
        eye, look = CAMS[cam]
        e.sim.set_camera_view(eye=eye, target=look)
        for _ in range(args.settle):
            frame = e.render()
        Image.fromarray(frame).save(os.path.join(args.out_dir, f"{cam}_{tag}.png"))


with torch.inference_mode():
    obs, _ = env.reset()
    goal = goal_pos_w().clone()
    obj = e.scene["object"]
    goal_marker = VisualizationMarkers(VisualizationMarkersCfg(
        prim_path="/Visuals/GoalSphere",
        markers={"goal": sim_utils.SphereCfg(radius=args.thresh, visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.05, 0.85, 0.25), emissive_color=(0.02, 0.45, 0.12)))}))
    goal_marker.visualize(translations=goal)
    for _ in range(240):  # 렌더러 예열 (물리는 진행하지 않는다)
        e.render()
    act_dim = e.action_manager.total_action_dim
    H = args.chunk_H
    q = deque((torch.zeros(1, H, act_dim, device=e.device) if H else torch.zeros(1, act_dim, device=e.device)) for _ in range(args.delay))
    idx = None if not H else min(args.delay if args.assume == "true" else int(args.assume), H - 1)
    min_dist, log = float("inf"), []
    for step in range(e.max_episode_length):
        out = policy(obs["policy"]).clone()
        q.append(out.view(1, H, act_dim) if H else out)
        a = q.popleft()
        if H:
            a = a[:, idx]
        dist = float(torch.norm(goal - obj.data.root_pos_w[:, :3], dim=1))
        min_dist = min(min_dist, dist)
        if step in args.steps:
            shoot(f"step{step:03d}")
            log.append((step, round(dist, 3)))
        obs, _, term, trunc, _ = env.step(a)
        if bool(term | trunc):
            print(f"[RENDER] episode ended at step {step + 1} terminated={bool(term)}", flush=True)
            break

print(f"[RENDER] delay={args.delay * e.step_dt * 1000:.0f}ms chunk_H={H} assume={args.assume} seed={args.seed} "
      f"min_dist={min_dist:.3f}m success={min_dist < args.thresh}", flush=True)
print("[RENDER] (step, dist_m):", log, flush=True)
env.close()
app.close()
