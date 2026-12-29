"""예보 효과 실험: 통신이 잠깐씩 끊기는 조건에서 "끊김을 미리 아는 로봇"과 "스스로 재는 로봇"을 견준다.

실행 (delay_sweep.py 와 같은 환경):
  OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab_ws/venv/bin/python -u forecast_sweep.py \
      --policy results/chunk/chunk_policy.pt --headless --K 3 --nets none 3:50 5:50 \
      --arms naive stamp stamp_extra fore fore_pr --seed 1 --out out.csv

설계 (결과를 보기 전에 정했다. 2026-11-18)

  통신 모델 (환경마다 따로, 1스텝 = 20ms)
    - 평소 왕복 지연은 1스텝이다. t스텝에 보낸 요청의 동작 묶음(청크)은 t+1스텝부터 쓸 수 있다.
    - 끊김은 연결된 스텝마다 확률 1/M 로 "다음 스텝부터" 시작해 정확히 L스텝 이어진다.
      끊긴 동안에는 요청을 보낼 수 없고 아무것도 도착하지 않는다.
    - 끊김이 풀린 첫 스텝에 로봇은 바로 새 요청을 보낸다 (모든 로봇 공통).

  요청 주기
    - 로봇은 K스텝에 한 번 요청한다. 그 사이에는 받아 둔 청크를 이어서 실행한다.
      K=1 이면 매 스텝 요청이고, 이때는 예보가 더해 줄 것이 없다(스스로 재는 로봇과 같아진다).

  로봇 (arms)
    naive        지연을 모름. 청크가 도착하면 0번 칸부터 차례로 실행한다.
    stamp        스스로 잼. 청크에 찍힌 관측 시각으로 나이를 알고, 그 나이의 칸을 실행한다.
    stamp_extra  stamp 에 추가 요청을 "아무 때나" 준다(스텝마다 확률 1/M). 예보 로봇이 요청을 더 보내서
                 유리한 것인지, 요청 시점이 맞아서 유리한 것인지 가르는 대조군.
    fore         예보를 받음(완벽). 끊김이 시작되기 1스텝 전에 알고, 그 스텝에 요청을 한 번 더 보낸다.
                 칸 고르기는 stamp 와 같다.
    fore_pr      예보가 틀리기도 함. 끊김을 재현율 --recall 로만 알아채고, 정밀도 --precision 에 맞는
                 비율로 헛경보(끊김이 없는데 미리 요청)를 낸다.

  성공 판정과 집계는 delay_sweep.py 와 같다 (에피소드 시작 시점의 목표에서 --thresh 안, 환경마다 앞의 N개 에피소드).
"""
import argparse
import csv
import math
import os

from isaaclab.app import AppLauncher

ARMS = ["naive", "stamp", "stamp_extra", "fore", "fore_pr"]
p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaac-Lift-Cube-Franka-Play-v0")
p.add_argument("--policy", required=True, help="청크 정책 (chunk_train.py 가 저장한 TorchScript)")
p.add_argument("--chunk_H", type=int, default=16)
p.add_argument("--num_envs", type=int, default=512)
p.add_argument("--episodes", type=int, default=2, help="환경 하나당 세는 에피소드 수")
p.add_argument("--thresh", type=float, default=0.02, help="성공 판정: 물체-목표 거리(m)")
p.add_argument("--K", type=int, nargs="+", default=[1], help="요청 주기(스텝)")
p.add_argument("--arms", nargs="+", default=["stamp"], choices=ARMS)
p.add_argument("--nets", nargs="+", default=["none"], help="none 또는 L:M (끊김 길이 L스텝, 평균 M스텝에 한 번)")
p.add_argument("--recall", type=float, default=0.89)
p.add_argument("--precision", type=float, default=0.90)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="forecast_sweep.csv", help="조건별 요약 CSV (있으면 이어 쓴다)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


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


def run(env, policy, K, arm, L, M):
    """환경마다 정확히 args.episodes 개의 에피소드를 센다. (에피소드 기록, 진단값) 반환."""
    e = env.unwrapped
    n, dev = e.num_envs, e.device
    obj = e.scene["object"]
    H, A = args.chunk_H, e.action_manager.total_action_dim
    ar = torch.arange(n, device=dev)
    obs, _ = env.reset()
    goal = goal_pos_w(e).clone()  # 목표는 에피소드 시작 시점 값으로 고정 (delay_sweep.py 와 같은 이유)

    buf = torch.zeros(n, H, A, device=dev)      # 지금 쓰는 청크. 첫 청크가 오기 전에는 0 액션
    pending = torch.zeros(n, H, A, device=dev)  # 지난 스텝에 요청해 이번 스텝에 도착할 청크
    pend = torch.zeros(n, dtype=torch.bool, device=dev)
    has = torch.zeros(n, dtype=torch.bool, device=dev)
    age = torch.zeros(n, dtype=torch.long, device=dev)  # 지금 쓰는 청크의 관측이 몇 스텝 전 것인가
    arr = torch.zeros(n, dtype=torch.long, device=dev)  # 지금 쓰는 청크가 도착한 지 몇 스텝인가
    since = torch.full((n,), K, dtype=torch.long, device=dev)  # 마지막 요청 뒤 지난 스텝
    down = torch.zeros(n, dtype=torch.long, device=dev)  # 남은 끊김 스텝 (0이면 연결됨)

    # 통신 난수는 환경 난수와 섞이지 않게 따로 둔다. 같은 시드와 통신 조건이면 로봇 종류가 달라도 끊김 순서가 같다.
    g_net = torch.Generator(device=dev).manual_seed(100003 * args.seed + 1009 * L + M)
    g_arm = torch.Generator(device=dev).manual_seed(200003 * args.seed + 1009 * L + M + 7)
    p_on = 1.0 / M if M else 0.0
    p_fa = p_on * args.recall * (1 - args.precision) / args.precision  # 헛경보 수 / 맞은 경보 수 = (1-정밀도)/정밀도

    min_dist = torch.full((n,), float("inf"), device=dev)
    ep_count = torch.zeros(n, dtype=torch.long, device=dev)
    records = []
    st = dict(steps=0, req=0, down=0, onsets=0, age_sum=0, age_n=0, age_down_sum=0, age_down_n=0, age_down_max=0)
    for _ in range(args.episodes * e.max_episode_length + 10):
        # 1) 지난 스텝에 보낸 요청의 청크가 도착한다
        buf[pend] = pending[pend]
        age[pend] = 1
        arr[pend] = 0
        has |= pend
        # 2) 이번 스텝의 관측으로 만든 청크 (요청을 보내는 환경만 쓴다)
        chunk = policy(obs["policy"]).view(n, H, A)
        up = down == 0
        onset = up & (torch.rand(n, generator=g_net, device=dev) < p_on)  # 다음 스텝부터 끊김
        since += 1
        send = up & (since >= K)
        if arm == "fore":
            send |= onset
        elif arm == "fore_pr":
            r = torch.rand(n, 2, generator=g_arm, device=dev)
            send |= onset & (r[:, 0] < args.recall)
            send |= up & ~onset & (r[:, 1] < p_fa)
        elif arm == "stamp_extra":
            send |= up & (torch.rand(n, generator=g_arm, device=dev) < p_on)
        pending[send] = chunk[send]
        pend = send.clone()
        since[send] = 0
        since[~up] = K  # 끊김이 풀리는 첫 스텝에 바로 요청하게 한다
        # 3) 실행할 칸
        idx = (arr if arm == "naive" else age).clamp(max=H - 1)
        a = buf[ar, idx]
        # 진단값
        st["steps"] += n
        st["req"] += int(send.sum())
        st["down"] += int((~up).sum())
        st["onsets"] += int(onset.sum())
        st["age_sum"] += int(age[has].sum())
        st["age_n"] += int(has.sum())
        hd = has & ~up
        if bool(hd.any()):
            st["age_down_sum"] += int(age[hd].sum())
            st["age_down_n"] += int(hd.sum())
            st["age_down_max"] = max(st["age_down_max"], int(age[hd].max()))
        # 4) 한 스텝 진행. step 이 끝난 환경을 자동으로 리셋하므로 거리는 step 전에 잰다
        min_dist = torch.minimum(min_dist, torch.norm(goal - obj.data.root_pos_w[:, :3], dim=1))
        ep_len = e.episode_length_buf + 1
        obs, _, term, trunc, _ = env.step(a)
        done = term | trunc
        age += 1
        arr += 1
        down = torch.where(onset, torch.full_like(down, L), (down - 1).clamp(min=0))
        if done.any():
            for i in done.nonzero().flatten().tolist():
                if ep_count[i] < args.episodes:  # 환경마다 앞의 N개만 센다
                    records.append((i, int(ep_count[i]), float(min_dist[i]), int(ep_len[i]), bool(term[i])))
            ep_count[done] += 1
            min_dist[done] = float("inf")
            # 리셋된 환경에는 이전 에피소드의 청크와 요청이 넘어가지 않게 비운다. 통신 상태(down)는 그대로 둔다
            buf[done] = 0
            pend[done] = False
            has[done] = False
            age[done] = 0
            arr[done] = 0
            since[done] = K
            goal[done] = goal_pos_w(e)[done]
        if bool((ep_count >= args.episodes).all()):
            break
    return records, st


env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.seed = args.seed
env = gym.make(args.task, cfg=env_cfg)
policy = torch.jit.load(args.policy, map_location=env.unwrapped.device).eval()
step_ms = env.unwrapped.step_dt * 1000
assert abs(step_ms - 20) < 1e-6, step_ms
print(f"[INFO] step_dt={step_ms:.1f}ms max_episode_length={env.unwrapped.max_episode_length} seed={args.seed}", flush=True)

nets = []
for s in args.nets:
    if s == "none":
        nets.append((0, 0))
    else:
        L_, M_ = (int(x) for x in s.split(":"))
        assert 1 <= L_ and L_ + max(args.K) + 1 <= args.chunk_H, "끊김 중에도 청크 안의 칸만 쓰도록 L+K+1 <= H"
        nets.append((L_, M_))

new_out = not os.path.exists(args.out)
with torch.inference_mode(), open(args.out, "a", newline="") as f:
    w = csv.writer(f)
    if new_out:
        w.writerow(["arm", "K", "L", "M", "seed", "thresh_m", "episodes", "successes", "success_rate", "ci95_low", "ci95_high",
                    "early_term_rate", "median_min_dist_m", "req_per_step", "down_frac", "onsets", "mean_age", "mean_age_down",
                    "max_age_down"])
    for K in args.K:
        for L, M in nets:
            for arm in args.arms:
                recs, st = run(env, policy, K, arm, L, M)
                n_ep = len(recs)
                k = sum(r[2] < args.thresh for r in recs)
                lo, hi = wilson(k, n_ep)
                early = sum(r[4] for r in recs) / max(n_ep, 1)
                med = sorted(r[2] for r in recs)[n_ep // 2] if n_ep else float("nan")
                req = st["req"] / st["steps"]
                dfrac = st["down"] / st["steps"]
                m_age = st["age_sum"] / max(st["age_n"], 1)
                m_age_d = st["age_down_sum"] / max(st["age_down_n"], 1)
                w.writerow([arm, K, L, M, args.seed, args.thresh, n_ep, k, round(k / max(n_ep, 1), 4), round(lo, 4), round(hi, 4),
                            round(early, 4), round(med, 4), round(req, 4), round(dfrac, 4), st["onsets"], round(m_age, 3),
                            round(m_age_d, 3), st["age_down_max"]])
                f.flush()
                print(f"[{arm}] K={K} L={L} M={M} seed={args.seed} episodes={n_ep} success={k / max(n_ep, 1):.1%} "
                      f"[{lo:.1%}, {hi:.1%}] req/step={req:.3f} down={dfrac:.1%} age={m_age:.2f} age_down={m_age_d:.2f} "
                      f"(max {st['age_down_max']})", flush=True)

env.close()
app.close()
