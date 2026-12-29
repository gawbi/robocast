"""긴 끊김 실험: 동작 묶음(청크) 길이를 넘는 끊김이 조작 도중에 한 번 올 때, 로봇의 대응 방식에 따라 무엇이 달라지는가.

실행 (forecast_sweep.py 와 같은 환경):
  OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab_ws/venv/bin/python -u blackout_sweep.py \
      --policy results/chunk/chunk_policy.pt --headless --onset_max 100 --L 0 10 25 50 100 \
      --arms ride stop local:3:0 local:3:25 --seed 1 --out out.csv --episodes_out episodes.csv

설계 (결과를 보기 전에 정했다. 2026-11-18)

  왜 따로 하는가
    - forecast_sweep.py 는 60~100ms 끊김만 봤고, 그 범위에서는 받아 둔 청크로 대부분 버텼다.
      청크는 16스텝(0.32초)이다. 그보다 긴 끊김에서는 청크가 바닥나므로 로봇이 무엇을 하느냐가 문제가 된다.

  통신 모델 (환경마다 따로, 1스텝 = 20ms)
    - 평소에는 매 스텝 요청하고 왕복 지연은 1스텝이다 (가장 좋은 평소 조건. 끊김의 영향만 보려는 것).
    - 끊김은 에피소드마다 정확히 한 번 온다. 시작 스텝 s 는 0 이상 --onset_max 미만에서 균등하게 뽑는다.
      s 스텝에 보낸 요청은 도착하고, s+1 부터 s+L 까지 L스텝 동안 요청도 도착도 없다.
      s+L+1 스텝에 다시 요청을 보내고 그 청크는 s+L+2 스텝부터 쓴다.
    - --onset_max 는 끊김 없는 조건(시드 0)에서 성공한 에피소드의 90%가 목표에 닿은 스텝으로 정한다.
      끊김이 작업 중에 오게 하려는 것이다. 얼마나 자주 오는지는 이 실험이 다루지 않는다(끊김 한 번의 피해를 잰다).
    - 끊김 시작 스텝은 시드마다 미리 뽑아 둔 표를 쓴다. 같은 시드면 로봇 종류와 끊김 길이가 달라도 같은 표다.
    - 로봇은 끊긴 첫 스텝에 끊긴 것을 안다고 둔다 (예보 없는 로봇에게 유리한 가정).

  로봇 (arms)
    ride         받아 둔 청크를 끝까지 쓰고(나이에 맞는 칸), 바닥나면 마지막 동작을 유지한다. 지금까지의 로봇.
    stop         끊긴 것을 안 스텝부터 직전 동작(명령)을 유지한다. 새 청크가 오면 재개.
                 처음에는 이것이 "그 자리에 멈춤"이라고 보고 설계했는데 틀렸다. 아래 "시드 0 점검 뒤 고친 것" 참고.
    brake        끊긴 것을 안 스텝의 관절 각도를 그대로 유지한다(중력 보상을 더한 목표 각도). 그리퍼 명령은 그대로 둔다.
                 진짜 "그 자리에 멈춤"이다. 새 청크가 오면 재개.
    local:D:W    내장 AI 로 넘긴다. 내장 AI 는 같은 정책을 로봇 안의 느린 컴퓨터로 돌리는 것으로 둔다:
                 추론 한 번에 D스텝이 걸리고 쉬지 않고 이어서 돌린다(청크의 D ~ 2D-1 번 칸을 쓰게 된다).
                 W 는 끊김을 안 뒤 내장 AI 가 첫 추론을 시작하기까지의 준비 시간이다.
                 W=0 은 "이미 준비됨"(늘 켜 두었거나, 예보를 받고 미리 깨움), W>0 은 "끊긴 뒤에야 깨움".
                 준비되기 전과 첫 내장 청크가 오기 전에는 ride 처럼 받아 둔 청크로 버틴다.
                 연결이 돌아와 엣지 청크가 오면 그것을 쓴다(더 새 관측으로 만든 청크만 받는다).
    localb:D:W   local 과 같되, 내장 AI 가 준비될 때까지 받아 둔 청크로 버티지 않고 brake 로 멈춰 있는다.
    localonly:D  참고용. 처음부터 끝까지 내장 AI 만 쓴다.
    fore:D:W:T   예보를 받는 로봇. 내장 AI 는 평소 꺼 두고 깨우는 데 W스텝이 걸린다. 예보는 끊김 T스텝 전에 온다.
                 예보를 받으면 그때 깨우기 시작하므로 끊긴 뒤 max(W-T, 0)스텝에 준비된다(local:D:max(W-T,0) 과 같다).
                 예보는 끊김의 --recall 비율만 알아챈다. 놓친 끊김에서는 끊긴 뒤에야 깨운다(local:D:W 와 같다).
                 헛경보는 쓸데없이 깨우는 것일 뿐 제어에는 영향이 없다고 둔다(전력 손해는 재지 않는다).
                 예보 없는 로봇은 local:D:W 다. 끊김에는 전조가 없어서 지난 지연으로는 짐작할 수 없다고 둔다.

  잴 것
    - 1차: 성공률 (에피소드 시작 시점의 목표에서 --thresh 안에 한 번이라도 든 에피소드의 비율. 지금까지와 같은 기준).
    - 2차: 완료 시간 (처음으로 --thresh 안에 든 스텝). 멈춰 있는 동안 잃는 시간을 보려는 것.
    - 에피소드별 기록을 --episodes_out 에 남긴다.

  미리 정한 비교 (끊김 길이마다)
    - 끊김의 피해: ride 와 끊김 없는 조건의 차이.
    - 대응 방식: stop - ride, local:D:0 - ride.
    - 준비 시간: local:D:0 - local:D:W. 예보가 준비 시간을 벌어 준다면 얻는 몫이다.
    - 끊김 길이를 미리 아는 로봇: 길이마다 ride 와 stop 중 나은 쪽. 한 가지만 쓰는 로봇과 견준다.

  시드 0 점검 뒤 고친 것 (본 실행인 시드 1~3 을 돌리기 전. 2026-11-18)
    - 내장 AI 의 추론 시간 D 는 2와 3으로 한다. 처음 생각은 3과 5였는데, 끊김 없는 조건에서 내장 AI 만으로 돌린
      성공률이 D=2 74.6%, D=3 25.6%, D=5 1.0% 였다. D=5 는 대신 쓸 수단이라는 가정 자체가 성립하지 않아 뺐다.
    - stop 은 그 자리에 멈추는 것이 아니었다. 이 환경의 동작은 관절 목표 각도이고 구동기가 무르기 때문에(강성 80),
      정책은 실제 각도보다 앞선 목표를 낸다. 그 명령을 유지하면 팔이 그 목표까지 계속 간다.
      시드 0 에서 stop 이 ride 보다 낮고 큐브를 떨어뜨린 비율이 높아서 알았다. stop 은 "직전 명령 유지"라는
      이름으로 그대로 재고, 진짜 정지인 brake 와, 멈췄다가 내장 AI 로 넘기는 localb 를 더했다.
      멈춘 동안 관절이 멈춘 자세에서 얼마나 벗어났는지(hold_drift_rad)를 함께 기록해 이 설명을 확인한다.
    - 끊김 길이를 미리 아는 로봇의 비교는 ride 와 brake 중 나은 쪽으로 본다.
    - 본 실행에서 볼 비교를 다시 적는다: brake - ride, local:D:0 - brake (성공률과 완료 시간 둘 다),
      local:D:0 - local:D:25, local:D:0 - localb:D:25. 완료 시간은 시간에 따른 누적 완료 비율로도 그린다(L=50, 100).

  예보 리드 타임 실험 (위 본 실행을 본 뒤에 더했다. 2026-11-18 낮)
    - 위 결과에서 "준비돼 있음"과 "0.5초 늦음"의 차이가 났으므로, 예보를 받는 로봇을 직접 넣어 견준다.
    - 내장 AI 는 추론 40ms(D=2), 깨우는 데 0.5초(W=25)로 둔다. 끊김은 1초와 2초.
    - 준비가 늦는 시간별 곡선: local:2:5, 10, 15, 20 (이미 잰 0 과 25 사이).
      완벽한 예보가 0.4, 0.3, 0.2, 0.1초 전에 올 때와 같다.
    - 틀리기도 하는 예보: fore:2:25:T, T = 5, 15, 25 (0.1, 0.3, 0.5초 전), 재현율 0.89.
      0.1초는 Rao 외(2022)가 예측한 범위이고 재현율도 그 논문 값이다. 0.3초와 0.5초 앞의 재현율은 가정이다.
    - 주 비교: 예보를 받는 로봇(fore:2:25:T)과 예보 없는 로봇(local:2:25)의 성공률과 완료 시간.
"""
import argparse
import csv
import math
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaac-Lift-Cube-Franka-Play-v0")
p.add_argument("--policy", required=True, help="청크 정책 (chunk_train.py 가 저장한 TorchScript)")
p.add_argument("--chunk_H", type=int, default=16)
p.add_argument("--num_envs", type=int, default=512)
p.add_argument("--episodes", type=int, default=2, help="환경 하나당 세는 에피소드 수")
p.add_argument("--thresh", type=float, default=0.02, help="성공 판정: 물체-목표 거리(m)")
p.add_argument("--L", type=int, nargs="+", default=[0], help="끊김 길이(스텝). 0 은 끊김 없음")
p.add_argument("--onset_max", type=int, default=100, help="끊김 시작 스텝의 상한(미만)")
p.add_argument("--arms", nargs="+", default=["ride"], help="ride | stop | brake | local:D:W | localb:D:W | localonly:D | fore:D:W:T")
p.add_argument("--recall", type=float, default=0.89, help="fore 로봇의 예보가 끊김을 알아채는 비율")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="blackout_sweep.csv", help="조건별 요약 CSV (있으면 이어 쓴다)")
p.add_argument("--episodes_out", default="", help="에피소드별 기록 CSV (있으면 이어 쓴다)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def parse_arm(s):
    parts = s.split(":")
    kind = parts[0]
    assert kind in ("ride", "stop", "brake", "local", "localb", "localonly", "fore"), s
    D = int(parts[1]) if len(parts) > 1 else 0
    W = int(parts[2]) if len(parts) > 2 else 0
    T = int(parts[3]) if len(parts) > 3 else 0
    assert kind in ("ride", "stop", "brake") or 1 <= D < args.chunk_H, s
    assert (kind == "fore") == (len(parts) == 4), s
    return kind, D, W, T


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


def run(env, policy, kind, D, W, L, onset_tab, T=0, hit_tab=None):
    """환경마다 정확히 args.episodes 개의 에피소드를 센다. (에피소드 기록, 진단값) 반환."""
    e = env.unwrapped
    n, dev = e.num_envs, e.device
    obj = e.scene["object"]
    robot = e.scene["robot"]
    arm = e.action_manager.get_term("arm_action")  # 관절 목표 = 동작 * scale + offset. 동작 벡터의 앞쪽 칸이 팔이다
    arm_ids, arm_dim = arm._joint_ids, arm.action_dim
    H, A = args.chunk_H, e.action_manager.total_action_dim
    ar = torch.arange(n, device=dev)
    obs, _ = env.reset()
    goal = goal_pos_w(e).clone()  # 목표는 에피소드 시작 시점 값으로 고정

    buf = torch.zeros(n, H, A, device=dev)          # 지금 쓰는 청크. 첫 청크가 오기 전에는 0 액션
    pending = torch.zeros(n, H, A, device=dev)      # 지난 스텝에 엣지로 요청해 이번 스텝에 도착할 청크
    pend = torch.zeros(n, dtype=torch.bool, device=dev)
    has = torch.zeros(n, dtype=torch.bool, device=dev)
    age = torch.zeros(n, dtype=torch.long, device=dev)   # 지금 쓰는 청크의 관측이 몇 스텝 전 것인가
    loc_pending = torch.zeros(n, H, A, device=dev)  # 내장 AI 가 추론 중인 청크
    loc_eta = torch.full((n,), -1, dtype=torch.long, device=dev)  # 내장 추론이 끝나기까지 남은 스텝 (-1 은 추론 없음)
    frozen = torch.zeros(n, dtype=torch.bool, device=dev)
    hold_a = torch.zeros(n, A, device=dev)        # 멈춘 동안 유지할 동작
    q_latch = torch.zeros(n, arm_dim, device=dev)  # 멈춘 순간의 관절 각도
    a_prev = torch.zeros(n, A, device=dev)
    ep_t = torch.zeros(n, dtype=torch.long, device=dev)  # 에피소드 안의 스텝
    ep_count = torch.zeros(n, dtype=torch.long, device=dev)
    onset = onset_tab[:, 0].clone()

    def ready_delay(ep_idx, rows):
        """끊긴 뒤 내장 AI 가 첫 추론을 시작하기까지의 스텝. fore 는 예보가 맞은 에피소드만 앞당겨진다."""
        if kind != "fore":
            return torch.full((int(rows.sum()) if rows.dtype == torch.bool else len(rows),), W, dtype=torch.long, device=dev)
        hit_ = hit_tab[rows, ep_idx.clamp(max=hit_tab.shape[1] - 1)]
        return torch.where(hit_, torch.full_like(ep_idx, max(W - T, 0)), torch.full_like(ep_idx, W))

    all_rows = torch.ones(n, dtype=torch.bool, device=dev)
    w_env = ready_delay(ep_count, all_rows)

    min_dist = torch.full((n,), float("inf"), device=dev)
    t_succ = torch.full((n,), -1, dtype=torch.long, device=dev)
    hit = torch.zeros(n, dtype=torch.bool, device=dev)  # 이번 에피소드에서 끊김이 실제로 시작됐는가
    records = []
    st = dict(steps=0, down=0, age_down_sum=0, age_down_n=0, loc_acc=0, frozen=0, drift_sum=0.0)
    for _ in range(args.episodes * e.max_episode_length + 10):
        # 1) 지난 스텝에 엣지로 보낸 요청의 청크가 도착한다
        buf[pend] = pending[pend]
        age[pend] = 1
        has |= pend
        frozen[pend] = False
        # 2) 내장 추론이 끝난 청크. 지금 쓰는 것보다 새 관측으로 만든 것만 받는다
        la = loc_eta == 0
        acc = la & (~has | (age > D))
        buf[acc] = loc_pending[acc]
        age[acc] = D
        has |= acc
        frozen[acc] = False
        loc_eta[la] = -1
        # 3) 이번 스텝의 관측으로 만든 청크와 연결 상태
        chunk = policy(obs["policy"]).view(n, H, A)
        if kind == "localonly":
            is_down = torch.ones(n, dtype=torch.bool, device=dev)
            down_el = ep_t.clone()
        else:
            is_down = (ep_t > onset) & (ep_t <= onset + L)
            down_el = ep_t - onset - 1  # 끊긴 뒤 지난 스텝 (끊긴 첫 스텝이 0)
        up = ~is_down
        hit |= is_down
        pending[up] = chunk[up]
        pend = up.clone()
        if kind in ("local", "localb", "localonly", "fore"):
            start = is_down & (down_el >= w_env) & (loc_eta < 0)
            loc_pending[start] = chunk[start]
            loc_eta[start] = D
        # 4) 실행할 동작
        a = buf[ar, age.clamp(max=H - 1)]
        if kind in ("stop", "brake", "localb"):
            q = robot.data.joint_pos[:, arm_ids]
            newly = is_down & (down_el == 0)  # 끊긴 것을 안 스텝
            if bool(newly.any()):
                if kind == "stop":
                    hold = a_prev.clone()
                else:
                    grav = robot.root_physx_view.get_gravity_compensation_forces()[:, arm_ids]
                    target = q + grav / robot.data.joint_stiffness[:, arm_ids]
                    hold = a_prev.clone()
                    hold[:, :arm_dim] = (target - arm._offset) / arm._scale
                hold_a[newly] = hold[newly]
                q_latch[newly] = q[newly]
                frozen |= newly
            a = torch.where(frozen.unsqueeze(1), hold_a, a)
            if bool(frozen.any()):
                st["drift_sum"] += float((q - q_latch)[frozen].abs().max(dim=1).values.sum())
        # 진단값
        st["steps"] += n
        st["down"] += int(is_down.sum())
        st["loc_acc"] += int(acc.sum())
        st["frozen"] += int(frozen.sum())
        hd = has & is_down
        if bool(hd.any()):
            st["age_down_sum"] += int(age[hd].sum())
            st["age_down_n"] += int(hd.sum())
        # 5) 한 스텝 진행. step 이 끝난 환경을 자동으로 리셋하므로 거리는 step 전에 잰다
        dist = torch.norm(goal - obj.data.root_pos_w[:, :3], dim=1)
        min_dist = torch.minimum(min_dist, dist)
        first = (t_succ < 0) & (dist < args.thresh)
        t_succ[first] = ep_t[first]
        ep_len = e.episode_length_buf + 1
        obs, _, term, trunc, _ = env.step(a)
        done = term | trunc
        age += 1
        loc_eta[loc_eta > 0] -= 1
        a_prev = a.clone()
        ep_t += 1
        if done.any():
            for i in done.nonzero().flatten().tolist():
                if ep_count[i] < args.episodes:  # 환경마다 앞의 N개만 센다
                    records.append((i, int(ep_count[i]), float(min_dist[i]), int(ep_len[i]), bool(term[i]), int(onset[i]),
                                    bool(hit[i]), int(t_succ[i])))
            ep_count[done] += 1
            min_dist[done] = float("inf")
            t_succ[done] = -1
            hit[done] = False
            # 리셋된 환경에는 이전 에피소드의 청크, 요청, 통신 상태가 넘어가지 않는다
            buf[done] = 0
            pend[done] = False
            has[done] = False
            age[done] = 0
            loc_eta[done] = -1
            frozen[done] = False
            hold_a[done] = 0
            a_prev[done] = 0
            ep_t[done] = 0
            onset[done] = onset_tab[done, ep_count[done].clamp(max=onset_tab.shape[1] - 1)]
            w_env[done] = ready_delay(ep_count[done], done)
            goal[done] = goal_pos_w(e)[done]
        if bool((ep_count >= args.episodes).all()):
            break
    return records, st


env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
env_cfg.seed = args.seed
env = gym.make(args.task, cfg=env_cfg)
dev = env.unwrapped.device
policy = torch.jit.load(args.policy, map_location=dev).eval()
step_ms = env.unwrapped.step_dt * 1000
assert abs(step_ms - 20) < 1e-6, step_ms
print(f"[INFO] step_dt={step_ms:.1f}ms max_episode_length={env.unwrapped.max_episode_length} seed={args.seed} "
      f"onset_max={args.onset_max}", flush=True)

# 끊김 시작 스텝 표. 시드만으로 정해지므로 로봇 종류와 끊김 길이가 달라도 같다.
g_net = torch.Generator(device=dev).manual_seed(100003 * args.seed + 17)
onset_tab = torch.randint(0, args.onset_max, (args.num_envs, args.episodes + 4), generator=g_net, device=dev)

# 예보가 끊김을 알아챘는지의 표. 끊김 시작 표와 마찬가지로 시드만으로 정해진다.
hit_tab = torch.rand(args.num_envs, args.episodes + 4, generator=g_net, device=dev) < args.recall

arms = [(s,) + parse_arm(s) for s in args.arms]
new_out = not os.path.exists(args.out)
new_ep = bool(args.episodes_out) and not os.path.exists(args.episodes_out)
f_ep = open(args.episodes_out, "a", newline="") if args.episodes_out else None
w_ep = csv.writer(f_ep) if f_ep else None
if new_ep:
    w_ep.writerow(["arm", "L", "seed", "env", "ep", "onset", "hit", "success", "t_succ", "min_dist_m", "ep_len", "term"])
with torch.inference_mode(), open(args.out, "a", newline="") as f:
    w = csv.writer(f)
    if new_out:
        w.writerow(["arm", "kind", "D", "W", "L", "onset_max", "seed", "thresh_m", "episodes", "successes", "success_rate",
                    "ci95_low", "ci95_high", "early_term_rate", "median_t_succ", "hit_rate", "down_frac", "mean_age_down",
                    "local_chunks", "frozen_frac", "hold_drift_rad"])
    for L in args.L:
        for name, kind, D, W, T in arms:
            # 결과가 정의상 ride 와 같은 조합은 돌리지 않는다
            if L == 0 and kind in ("stop", "brake", "local", "localb"):
                continue
            if L > 0 and kind == "localonly":
                continue
            if kind in ("local", "localb", "fore") and W >= L:
                continue
            recs, st = run(env, policy, kind, D, W, L, onset_tab, T, hit_tab)
            n_ep = len(recs)
            k = sum(r[2] < args.thresh for r in recs)
            assert k == sum(r[7] >= 0 for r in recs)
            lo, hi = wilson(k, n_ep)
            early = sum(r[4] for r in recs) / max(n_ep, 1)
            ts = sorted(r[7] if r[7] >= 0 else 10 ** 9 for r in recs)  # 실패는 끝내 닿지 못한 것으로 친다
            med_t = ts[n_ep // 2] if n_ep and ts[n_ep // 2] < 10 ** 9 else -1
            hit_rate = sum(r[6] for r in recs) / max(n_ep, 1)
            m_age_d = st["age_down_sum"] / max(st["age_down_n"], 1)
            w.writerow([name, kind, D, W, L, args.onset_max, args.seed, args.thresh, n_ep, k, round(k / max(n_ep, 1), 4),
                        round(lo, 4), round(hi, 4), round(early, 4), med_t, round(hit_rate, 4),
                        round(st["down"] / st["steps"], 4), round(m_age_d, 2), st["loc_acc"],
                        round(st["frozen"] / st["steps"], 4), round(st["drift_sum"] / max(st["frozen"], 1), 4)])
            f.flush()
            if w_ep:
                for r in recs:
                    w_ep.writerow([name, L, args.seed, r[0], r[1], r[5], int(r[6]), int(r[7] >= 0), r[7], round(r[2], 4), r[3],
                                   int(r[4])])
                f_ep.flush()
            print(f"[{name}] L={L} seed={args.seed} episodes={n_ep} success={k / max(n_ep, 1):.1%} [{lo:.1%}, {hi:.1%}] "
                  f"median_t={med_t} early={early:.1%} hit={hit_rate:.1%} age_down={m_age_d:.2f} local_chunks={st['loc_acc']} "
                  f"drift={st['drift_sum'] / max(st['frozen'], 1):.3f}rad",
                  flush=True)
if f_ep:
    f_ep.close()
env.close()
app.close()
