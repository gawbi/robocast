"""지연 주입 스윕: 액션 지연(k스텝)과 드롭(p)에 따른 Franka Lift 성공률을 CSV로 저장한다.

실행 (Isaac Lab 폴더에서):
  ./isaaclab.sh -p delay_sweep.py --policy <.../exported/policy.pt> --headless
"""
import argparse
import csv
from collections import deque

try:
    from isaaclab.app import AppLauncher
except ImportError:  # Isaac Lab 1.x
    from omni.isaac.lab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaac-Lift-Cube-Franka-Play-v0")
p.add_argument("--policy", required=True, help="play.py가 내보낸 exported/policy.pt")
p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 8, 10], help="지연(제어 스텝 수)")
p.add_argument("--drop", type=float, default=0.0, help="패킷 드롭 확률 (드롭 시 직전 액션 유지)")
p.add_argument("--episodes", type=float, default=2, help="지연값마다 에피소드 길이의 몇 배를 돌릴지")
p.add_argument("--thresh", type=float, default=0.05, help="성공 판정: 물체-목표 거리(m)")
p.add_argument("--adapt", action="store_true", help="adapt() 적용 곡선도 함께 측정")
p.add_argument("--out", default="delay_sweep.csv")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

try:
    import isaaclab_tasks  # noqa: F401
    from isaaclab.utils.math import combine_frame_transforms
    from isaaclab_tasks.utils import parse_env_cfg
except ImportError:  # Isaac Lab 1.x
    import omni.isaac.lab_tasks  # noqa: F401
    from omni.isaac.lab.utils.math import combine_frame_transforms
    from omni.isaac.lab_tasks.utils import parse_env_cfg


def delayed(q, x):
    """길이 k인 큐에 x를 넣고 k스텝 전 값을 꺼낸다."""
    q.append(x)
    return q.popleft()


_q = deque([0, 0])
assert [delayed(_q, i) for i in (1, 2, 3)] == [0, 0, 1]  # 2스텝 지연 자가 점검


def adapt(action, prev_applied, delay_steps):
    """로봇 쪽 지연 적응. 늦게 도착한 action을 그대로 쓸지, 어떻게 완화할지 정한다.

    action:       지금 도착한(이미 delay_steps만큼 낡은) 액션, (num_envs, act_dim)
    prev_applied: 직전 스텝에 실제로 적용한 액션, 같은 shape
    delay_steps:  현재 지연 (1스텝 = 20ms)
    마지막 차원은 그리퍼(부호만 의미 있음)라 섞으면 안 될 수 있다.
    """
    # TODO: 여기를 채우세요. 지금은 그대로 통과(적응 없음)입니다.
    return action


def goal_dist(e):
    robot, obj = e.scene["robot"], e.scene["object"]
    cmd = e.command_manager.get_command("object_pose")  # 로봇 베이스 기준 목표
    goal_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, cmd[:, :3])
    return torch.norm(goal_w - obj.data.root_pos_w, dim=1)


def run(env, policy, delay, adapt_on):
    e = env.unwrapped
    n, dev = e.num_envs, e.device
    obs, _ = env.reset()
    applied = torch.zeros(n, e.action_manager.total_action_dim, device=dev)
    q = deque(torch.zeros_like(applied) for _ in range(delay))
    reached = torch.zeros(n, dtype=torch.bool, device=dev)
    episodes = successes = 0
    for _ in range(int(args.episodes * e.max_episode_length)):
        a = delayed(q, policy(obs["policy"]))
        if adapt_on:
            a = adapt(a, applied, delay)
        dropped = torch.rand(n, 1, device=dev) < args.drop
        applied = torch.where(dropped, applied, a)
        reached |= goal_dist(e) < args.thresh
        obs, _, term, trunc, _ = env.step(applied)
        done = term | trunc
        episodes += int(done.sum())
        successes += int(reached[done].sum())
        # 리셋된 환경에는 이전 에피소드의 액션이 넘어가지 않게 비운다
        reached[done] = False
        applied[done] = 0
        for t in q:
            t[done] = 0
    return episodes, successes / max(episodes, 1)


env = gym.make(args.task, cfg=parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs))
policy = torch.jit.load(args.policy, map_location=env.unwrapped.device).eval()
step_ms = env.unwrapped.step_dt * 1000

with torch.inference_mode(), open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mode", "delay_steps", "delay_ms", "drop", "episodes", "success_rate"])
    for mode in ["none", "adapt"] if args.adapt else ["none"]:
        for d in args.delays:
            eps, sr = run(env, policy, d, mode == "adapt")
            w.writerow([mode, d, round(d * step_ms), args.drop, eps, round(sr, 4)])
            f.flush()
            print(f"[{mode}] delay={d * step_ms:.0f}ms drop={args.drop} episodes={eps} success={sr:.1%}")

env.close()
app.close()
