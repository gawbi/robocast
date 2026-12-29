"""정책 실행 장면을 Isaac Sim 으로 렌더링해 PNG 프레임으로 저장한다 (제안서 삽입용).

실행:
  OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab_ws/venv/bin/python -u capture_frames.py \
      --policy results/policy/policy.pt --headless --delay 3 --out_dir results/frames/d3_none

지연 주입과 적응은 delay_sweep.py 와 같은 방식이다 (적응은 lead 외삽, g = min(c*k, gmax)).
환경 1개, 지정한 시드의 첫 에피소드를 그대로 찍는다 (여러 번 찍어 고르지 않는다).
"""
import argparse
import os
from collections import deque

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaac-Lift-Cube-Franka-Play-v0")
p.add_argument("--policy", required=True)
p.add_argument("--delay", type=int, default=0, help="지연(제어 스텝 수, 1스텝=20ms)")
p.add_argument("--adapt", action="store_true")
p.add_argument("--adapt_c", type=float, default=0.25)
p.add_argument("--adapt_gmax", type=float, default=0.75)
p.add_argument("--chunk_H", type=int, default=0, help="액션 청크 정책이면 청크 길이 (delay_sweep.py 와 같은 뜻)")
p.add_argument("--assume", default="true", help="청크 정책에서 로봇이 믿는 지연: true=실제와 같음, 0=모름, 정수=그 값")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--every", type=int, default=25, help="몇 스텝마다 저장할지")
p.add_argument("--thresh", type=float, default=0.02)
p.add_argument("--out_dir", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
env_cfg.seed = args.seed
env_cfg.viewer.origin_type = "env"
env_cfg.viewer.env_index = 0
env_cfg.viewer.eye = (1.40, -1.05, 0.80)
env_cfg.viewer.lookat = (0.42, 0.0, 0.24)
env_cfg.commands.object_pose.debug_vis = False  # 기본 좌표축 표시는 끄고 아래에서 목표를 초록 구로 그린다
env_cfg.viewer.resolution = (1280, 720)
env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
e = env.unwrapped
policy = torch.jit.load(args.policy, map_location=e.device).eval()
os.makedirs(args.out_dir, exist_ok=True)


def goal_pos_w():
    robot = e.scene["robot"]
    cmd = e.command_manager.get_command("object_pose")
    g, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, cmd[:, :3])
    return g


with torch.inference_mode():
    obs, _ = env.reset()
    goal = goal_pos_w().clone()
    obj = e.scene["object"]
    # 목표 지점: 반지름 = 성공 기준(args.thresh) 인 초록 구
    goal_marker = VisualizationMarkers(VisualizationMarkersCfg(
        prim_path="/Visuals/GoalSphere",
        markers={"goal": sim_utils.SphereCfg(radius=args.thresh, visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.05, 0.85, 0.25), emissive_color=(0.02, 0.45, 0.12)))}))
    goal_marker.visualize(translations=goal)
    for _ in range(200):  # 렌더러 예열: 렌더 프로덕트 생성 후 재질·텍스처 로딩이 끝날 때까지 (물리는 진행하지 않는다)
        e.render()
    applied = torch.zeros(1, e.action_manager.total_action_dim, device=e.device)
    prev_arrived = torch.zeros_like(applied)
    H, act_dim = args.chunk_H, applied.shape[1]
    q = deque((torch.zeros(1, H, act_dim, device=e.device) if H else torch.zeros_like(applied)) for _ in range(args.delay))
    idx = None if not H else min(args.delay if args.assume == "true" else int(args.assume), H - 1)
    min_dist, log = float("inf"), []
    for step in range(e.max_episode_length):
        out = policy(obs["policy"]).clone()
        q.append(out.view(1, H, act_dim) if H else out)
        arrived = q.popleft()
        if H:
            arrived = arrived[:, idx]  # 도착한 청크에서 믿는 지연만큼 건너뛴 칸
        a = arrived
        if args.adapt and args.delay > 0:
            g = min(args.adapt_c * args.delay, args.adapt_gmax)
            a = arrived + g * (arrived - prev_arrived)
            a[:, -1] = arrived[:, -1]
        prev_arrived = arrived
        applied = a
        dist = float(torch.norm(goal - obj.data.root_pos_w[:, :3], dim=1))
        min_dist = min(min_dist, dist)
        if step % args.every == 0 or step == e.max_episode_length - 1:
            frame = e.render()
            Image.fromarray(frame).save(os.path.join(args.out_dir, f"step{step:03d}.png"))
            log.append((step, round(step * e.step_dt, 2), round(dist, 3)))
        obs, _, term, trunc, _ = env.step(applied)
        if bool(term | trunc):
            print(f"[CAPTURE] episode ended at step {step + 1} terminated={bool(term)}", flush=True)
            break

print(f"[CAPTURE] delay={args.delay * e.step_dt * 1000:.0f}ms adapt={args.adapt} chunk_H={H} assume={args.assume} seed={args.seed} "
      f"min_dist={min_dist:.3f}m success={min_dist < args.thresh}", flush=True)
print("[CAPTURE] (step, t_s, dist_m):", log, flush=True)
env.close()
app.close()
