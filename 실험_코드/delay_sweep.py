"""지연 주입 스윕: 액션 지연(k스텝)과 드롭(p)에 따른 Franka Lift 성공률을 CSV로 저장한다.

실행 (Isaac Lab v2.3.2 + Isaac Sim 5.1, ~/isaaclab_ws/venv):
  OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab_ws/venv/bin/python delay_sweep.py \
      --policy <.../exported/policy.pt> --headless --adapt

성공 판정: 에피소드 중 한 번이라도 물체가 "그 에피소드의 목표" 로부터 --thresh(m) 안에 들어오면 성공.
거리 계산은 Isaac Lab Lift 의 mdp.object_reached_goal 과 같다.
"""
import argparse
import csv
import math
import os
from collections import deque

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaac-Lift-Cube-Franka-Play-v0")
p.add_argument("--policy", required=True, help="play.py가 내보낸 exported/policy.pt")
p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 8, 10], help="지연(제어 스텝 수)")
p.add_argument("--drop", type=float, default=0.0, help="패킷 드롭 확률 (드롭 시 직전 액션 유지)")
p.add_argument("--episodes", type=int, default=2, help="환경 하나당 세는 에피소드 수")
p.add_argument("--thresh", type=float, default=0.05, help="성공 판정: 물체-목표 거리(m)")
p.add_argument("--adapt", action="store_true", help="adapt() 적용 곡선도 함께 측정")
p.add_argument("--adapt_only", action="store_true", help="adapt() 적용 곡선만 측정")
p.add_argument("--adapt_method", choices=["blend", "lead"], default="lead",
               help="blend=직전 적용 액션과 섞기(늦추기), lead=지연만큼 선형 외삽(앞당기기)")
p.add_argument("--adapt_c", type=float, default=0.5,
               help="적응 강도 c. blend: alpha=1/(1+c*k). lead: 외삽 계수 beta=c (1이면 k스텝 전부 외삽)")
p.add_argument("--adapt_gmax", type=float, default=float("inf"),
               help="lead 의 총 외삽량 상한: g = min(c*k, gmax)")
p.add_argument("--fixed_g", type=float, nargs="+", default=None,
               help="지연 값과 무관하게 고정한 외삽 세기 목록. 지연 0에서도 보정을 건다(지연을 모르는 보정). "
                    "주면 이 조건들만 측정한다")
p.add_argument("--chunk_H", type=int, default=0,
               help="액션 청크 정책의 청크 길이 H. 0이면 액션 하나를 내는 정책(기본). "
                    "H>0이면 정책 출력은 (N, H*act) 이고 [j] 는 관측 시점에서 j스텝 뒤에 실행할 액션이다")
p.add_argument("--assume", nargs="+", default=["true"],
               help="청크 정책에서 로봇이 믿는 지연(스텝) 목록. true=실제 지연과 같음(지연을 앎), 0=지연을 모름, "
                    "정수=그 값으로 믿음. 도착한 청크의 [믿는 지연] 칸을 실행한다")
p.add_argument("--last_action", choices=["applied", "own"], default="applied",
               help="관측의 last_action 항: applied=로봇에 실제 적용된 액션(환경 기본), own=정책 자신의 직전 출력")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="delay_sweep.csv", help="조건별 요약 CSV (있으면 이어 쓴다)")
p.add_argument("--episodes_out", default=None, help="에피소드별 기록 CSV (있으면 이어 쓴다)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def delayed(q, x):
    """길이 k인 큐에 x를 넣고 k스텝 전 값을 꺼낸다."""
    q.append(x)
    return q.popleft()


_q = deque([0, 0])
assert [delayed(_q, i) for i in (1, 2, 3)] == [0, 0, 1]  # 2스텝 지연 자가 점검


def adapt(action, prev_arrived, prev_applied, delay_steps, fixed_g=None):
    """로봇 쪽 지연 적응. 네트워크가 알려 준 지연(delay_steps)을 써서 늦게 도착한 액션을 고친다.

    action:       지금 도착한(이미 delay_steps만큼 낡은) 액션, (num_envs, act_dim)
    prev_arrived: 한 스텝 전에 도착했던 액션 (적응 전 원본), 같은 shape
    prev_applied: 직전 스텝에 실제로 적용한 액션, 같은 shape
    delay_steps:  현재 지연 (1스텝 = 20ms)

    blend: out = prev_applied + alpha * (action - prev_applied), alpha = 1/(1 + c*k)   (늦추기)
    lead:  out = action + g * (action - prev_arrived), g = min(c*k, gmax)             (앞으로 선형 외삽)
    지연 0이면 둘 다 그대로 통과한다. 마지막 차원은 그리퍼(부호만 의미 있음)라 건드리지 않는다.
    """
    if fixed_g is not None:
        # 지연을 모르는 보정: 지연 값(0 포함)에 상관없이 같은 세기로 외삽한다
        out = action + fixed_g * (action - prev_arrived)
        out[:, -1] = action[:, -1]
        return out
    if delay_steps <= 0:
        return action
    if args.adapt_method == "blend":
        alpha = 1.0 / (1.0 + args.adapt_c * delay_steps)
        out = prev_applied + alpha * (action - prev_applied)
    else:
        g = min(args.adapt_c * delay_steps, args.adapt_gmax)
        out = action + g * (action - prev_arrived)
    out[:, -1] = action[:, -1]
    return out


def goal_pos_w(e):
    """현재 목표 위치(월드 좌표). 커맨드는 로봇 베이스 기준이다."""
    robot = e.scene["robot"]
    cmd = e.command_manager.get_command("object_pose")
    goal_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, cmd[:, :3])
    return goal_w


def wilson(k, n, z=1.96):
    """이항 비율의 95% Wilson 신뢰구간."""
    if n == 0:
        return 0.0, 0.0
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def run(env, policy, delay, adapt_on, fixed_g=None, assume=None):
    """환경마다 정확히 args.episodes 개의 에피소드를 센다. 에피소드별 (env, ep, 최소거리, 길이, 조기종료) 반환."""
    e = env.unwrapped
    n, dev = e.num_envs, e.device
    obj = e.scene["object"]
    obs, _ = env.reset()
    # 목표는 에피소드 시작 시점 값으로 고정한다. 재추첨 주기(5초)가 에피소드 길이(5초)와 같아서
    # 마지막 스텝 근처에 목표가 바뀔 수 있는데, 바뀐 목표로 판정하지 않기 위해서다.
    goal = goal_pos_w(e).clone()
    applied = torch.zeros(n, e.action_manager.total_action_dim, device=dev)
    H = args.chunk_H
    # 큐에는 정책 출력이 통째로 들어간다 (청크 정책이면 (n, H, act)). 도착 전에는 0 액션이다.
    q = deque((torch.zeros(n, H, applied.shape[1], device=dev) if H else torch.zeros_like(applied)) for _ in range(delay))
    idx = None if not H else min(delay if assume == "true" else int(assume), H - 1)
    min_dist = torch.full((n,), float("inf"), device=dev)
    ep_count = torch.zeros(n, dtype=torch.long, device=dev)
    records = []
    act_dim = applied.shape[1]
    last_out = torch.zeros_like(applied)  # 정책 자신의 직전 출력 (--last_action own 용)
    prev_arrived = torch.zeros_like(applied)  # 한 스텝 전에 도착한 액션 (lead 외삽용)
    for _ in range(args.episodes * e.max_episode_length + 10):
        o = obs["policy"]
        if args.last_action == "own":
            # 관측 벡터의 마지막 act_dim 칸이 last_action 항이다 (실행 시 항 순서를 assert 로 확인)
            o = o.clone()
            o[:, -act_dim:] = last_out
        if H:
            # 청크 정책: 매 스텝 관측을 보내고, delay 스텝 전 관측으로 만든 청크가 지금 도착한다.
            # 로봇은 그 청크에서 "믿는 지연"만큼 건너뛴 칸을 실행한다.
            chunk = policy(o).view(n, H, act_dim)
            last_out = chunk[:, 0].clone()
            a = delayed(q, chunk.clone())[:, idx]
        else:
            last_out = policy(o).clone()
            arrived = delayed(q, last_out.clone())
            a = adapt(arrived, prev_arrived, applied, delay, fixed_g) if adapt_on else arrived
            prev_arrived = arrived
        dropped = torch.rand(n, 1, device=dev) < args.drop
        applied = torch.where(dropped, applied, a)
        # step 이 끝난 환경을 자동으로 리셋하므로 거리는 step 전에 잰다
        min_dist = torch.minimum(min_dist, torch.norm(goal - obj.data.root_pos_w[:, :3], dim=1))
        ep_len = e.episode_length_buf + 1
        obs, _, term, trunc, _ = env.step(applied)
        done = term | trunc
        if done.any():
            for i in done.nonzero().flatten().tolist():
                if ep_count[i] < args.episodes:  # 환경마다 앞의 N개만 센다 (짧은 실패 에피소드 과대 집계 방지)
                    records.append((i, int(ep_count[i]), float(min_dist[i]), int(ep_len[i]), bool(term[i])))
            ep_count[done] += 1
            min_dist[done] = float("inf")
            # 리셋된 환경에는 이전 에피소드의 액션이 넘어가지 않게 비운다
            applied[done] = 0
            last_out[done] = 0
            prev_arrived[done] = 0
            for t in q:
                t[done] = 0
            goal[done] = goal_pos_w(e)[done]
        if bool((ep_count >= args.episodes).all()):
            break
    return records


env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.seed = args.seed
env = gym.make(args.task, cfg=env_cfg)
if args.policy == "script":  # 학습하지 않은 스크립트 전문가 (scripted_expert.py). 환경의 상태를 직접 읽는다
    from scripted_expert import ScriptedExpert
    policy = ScriptedExpert(env)
else:
    policy = torch.jit.load(args.policy, map_location=env.unwrapped.device).eval()
step_ms = env.unwrapped.step_dt * 1000
print(f"[INFO] step_dt={step_ms:.1f}ms max_episode_length={env.unwrapped.max_episode_length} "
      f"obs={env.unwrapped.observation_manager.group_obs_dim} act={env.unwrapped.action_manager.total_action_dim}")

_terms = env.unwrapped.observation_manager.active_terms["policy"]
assert _terms[-1] == "actions", f"last_action 항이 관측의 마지막이 아니다: {_terms}"
print(f"[INFO] obs terms={_terms} last_action={args.last_action}", flush=True)

modes = ["adapt"] if args.adapt_only else (["none", "adapt"] if args.adapt else ["none"])
new_out = not os.path.exists(args.out)
ep_f = ep_w = None
if args.episodes_out:
    new_ep = not os.path.exists(args.episodes_out)
    ep_f = open(args.episodes_out, "a", newline="")
    ep_w = csv.writer(ep_f)
    if new_ep:
        ep_w.writerow(["mode", "adapt_c", "delay_steps", "drop", "seed", "env", "ep", "min_dist_m", "length", "terminated"])

with torch.inference_mode(), open(args.out, "a", newline="") as f:
    w = csv.writer(f)
    if new_out:
        w.writerow(["mode", "adapt_c", "last_action", "delay_steps", "delay_ms", "drop", "seed", "thresh_m", "episodes", "successes",
                    "success_rate", "ci95_low", "ci95_high", "early_term_rate", "median_min_dist_m"])
    if args.chunk_H:
        conds = [("chunk", f"assume:{a}", a) for a in args.assume]
    elif args.fixed_g:
        conds = [("fixed", f"lead:fixed_g{g}", g) for g in args.fixed_g]
    else:
        conds = [(m, f"{args.adapt_method}:{args.adapt_c}:gmax{args.adapt_gmax}" if m == "adapt" else "", None) for m in modes]
    for mode, c, extra in conds:
        for d in args.delays:
            if mode == "chunk":
                recs = run(env, policy, d, False, None, extra)
            else:
                recs = run(env, policy, d, mode != "none", extra)
            n_ep = len(recs)
            k = sum(r[2] < args.thresh for r in recs)
            lo, hi = wilson(k, n_ep)
            early = sum(r[4] for r in recs) / max(n_ep, 1)
            med = sorted(r[2] for r in recs)[n_ep // 2] if n_ep else float("nan")
            w.writerow([mode, c, args.last_action, d, round(d * step_ms), args.drop, args.seed, args.thresh, n_ep, k,
                        round(k / max(n_ep, 1), 4), round(lo, 4), round(hi, 4), round(early, 4), round(med, 4)])
            f.flush()
            if ep_w:
                ep_w.writerows([mode, c, d, args.drop, args.seed, *r[:2], round(r[2], 4), r[3], int(r[4])] for r in recs)
                ep_f.flush()
            print(f"[{mode}] delay={d * step_ms:.0f}ms drop={args.drop} seed={args.seed} episodes={n_ep} "
                  f"success={k / max(n_ep, 1):.1%} [{lo:.1%}, {hi:.1%}] early_term={early:.1%} median_min_dist={med:.3f}m",
                  flush=True)

if ep_f:
    ep_f.close()
env.close()
app.close()
