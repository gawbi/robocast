"""액션 청크 정책 모방학습용 데이터 수집.

전문가(RL) 정책으로 Franka Lift 를 지연 없이 굴리면서 (관측, 전문가 액션) 시계열을 모은다.
환경의 일부에는 실행 액션에 작은 잡음을 섞는다(DART). 전문가 궤적에서 조금 벗어난 상태도 배우게 하기 위해서다.
기록하는 액션은 잡음을 섞기 전의 전문가 액션이다.

실행:
  OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab_ws/venv/bin/python -u chunk_collect.py \
      --policy results/policy/policy.pt --headless --out results/chunk/expert_data.pt
"""
import argparse

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaac-Lift-Cube-Franka-Play-v0")
p.add_argument("--policy", required=True)
p.add_argument("--num_envs", type=int, default=2048)
p.add_argument("--steps", type=int, default=1000, help="제어 스텝 수 (에피소드 하나가 250스텝)")
p.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.1],
               help="환경마다 돌아가며 쓰는 실행 잡음 표준편차 (액션 단위, 그리퍼 제외)")
p.add_argument("--chunk_policy", default=None,
               help="주면 이 청크 정책으로 로봇을 굴리고(DAgger), 전문가는 답만 단다. 환경마다 지연 0~--max_delay 를 돌아가며 준다")
p.add_argument("--chunk_H", type=int, default=16)
p.add_argument("--max_delay", type=int, default=10)
p.add_argument("--naive_every", type=int, default=4, help="환경 묶음 넷 중 하나는 지연을 모르는 방식(청크의 0번 칸)으로 굴린다")
p.add_argument("--seed", type=int, default=100, help="평가 시드(0~3)와 겹치지 않게 한다")
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.seed = args.seed
env = gym.make(args.task, cfg=env_cfg)
e = env.unwrapped
dev, n = e.device, e.num_envs
if args.policy == "script":  # 학습하지 않은 스크립트 전문가 (scripted_expert.py). 환경의 상태를 직접 읽는다
    from scripted_expert import ScriptedExpert
    policy = ScriptedExpert(env)
else:
    policy = torch.jit.load(args.policy, map_location=dev).eval()
act_dim = e.action_manager.total_action_dim
sigma = torch.tensor(args.noise, device=dev)[torch.arange(n, device=dev) % len(args.noise)].unsqueeze(1)

H = args.chunk_H
chunk_policy = torch.jit.load(args.chunk_policy, map_location=dev).eval() if args.chunk_policy else None
ar = torch.arange(n, device=dev)
delay = ar % (args.max_delay + 1) if chunk_policy else torch.zeros(n, dtype=torch.long, device=dev)
aware = ((ar // (args.max_delay + 1)) % args.naive_every != 0) if chunk_policy else torch.ones(n, dtype=torch.bool, device=dev)
exec_idx = torch.where(aware, delay, torch.zeros_like(delay)).clamp_max(H - 1)  # 실행하는 청크 칸
hist = torch.zeros(args.max_delay + 1, n, H, act_dim, device=dev)  # hist[k] = k스텝 전에 만든 청크

with torch.inference_mode():
    obs, _ = env.reset()
    obs_dim = obs["policy"].shape[1]
    obs_buf = torch.empty(args.steps, n, obs_dim, device=dev)
    act_buf = torch.empty(args.steps, n, act_dim, device=dev)
    done_buf = torch.zeros(args.steps, n, dtype=torch.bool, device=dev)
    for t in range(args.steps):
        o = obs["policy"]
        a = policy(o)
        obs_buf[t], act_buf[t] = o, a
        if chunk_policy is None:
            noisy = a.clone()
            noisy[:, :-1] += sigma * torch.randn(n, act_dim - 1, device=dev)
        else:
            hist = torch.roll(hist, 1, dims=0)
            hist[0] = chunk_policy(o).view(n, H, act_dim)
            noisy = hist[delay, ar, exec_idx]  # delay 스텝 전에 만든 청크의 exec_idx 칸 (도착 전이면 0 액션)
        obs, _, term, trunc, _ = env.step(noisy)
        done_buf[t] = term | trunc  # t 스텝을 실행한 뒤 에피소드가 끝났는가
        hist[:, done_buf[t]] = 0
        if t % 250 == 0:
            print(f"[collect] step {t}/{args.steps}", flush=True)

# only_idx: 이 환경의 데이터로 가르칠 청크 칸. -1 이면 모든 칸(지연 없는 전문가 궤적).
only_idx = exec_idx.cpu() if chunk_policy else torch.full((n,), -1, dtype=torch.long)
torch.save({"obs": obs_buf.cpu(), "act": act_buf.cpu(), "done": done_buf.cpu(), "sigma": sigma.cpu(), "only_idx": only_idx,
            "step_dt": e.step_dt, "task": args.task, "seed": args.seed}, args.out)
a = act_buf.reshape(-1, act_dim)
print(f"[collect] saved {args.out}: steps={args.steps} envs={n} obs_dim={obs_dim} act_dim={act_dim}")
print(f"[collect] action mean={a.mean(0).cpu().numpy().round(3)} std={a.std(0).cpu().numpy().round(3)}")
print(f"[collect] early terminations={(done_buf.sum().item() - n * (args.steps // e.max_episode_length))}", flush=True)
env.close()
app.close()
