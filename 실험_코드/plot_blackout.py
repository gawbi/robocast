"""긴 끊김 실험의 표와 그래프.

  results/blackout/blackout_tradeoff.png   끊김 1초, 2초에서 로봇 종류별 성공률과 완료 시간
  results/blackout/blackout_success.png    끊김 길이에 따른 성공률
  results/blackout/blackout_ecdf.png       시간에 따른 누적 완료 비율

실행: ~/isaaclab_ws/venv/bin/python plot_blackout.py [--csv CSV] [--episodes CSV]
시드별 행을 합쳐(성공 수 / 에피소드 수) 비율과 신뢰구간을 다시 계산하고, 표를 표준 출력에 쓴다.
"""
import argparse
import collections
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--csv", default="results/blackout/final_blackout.csv")
p.add_argument("--episodes", default="results/blackout/final_blackout_episodes.csv")
p.add_argument("--outdir", default="results/blackout")
args = p.parse_args()

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False
SURFACE, INK, INK2, GRID, GRAY, LIGHT, KEY = "#fafafa", "#0b0b0b", "#5c5c5c", "#e2e2e2", "#8a8a8a", "#b9b9b9", "#2458F2"
DT = 0.02
INF = 10 ** 9

LABEL = {
    "ride": "받아 둔 동작을 끝까지 씀",
    "stop": "직전 명령을 유지",
    "brake": "그 자리에 멈춤",
    "local:2:0": "내장 AI(40ms)로 전환, 준비돼 있음",
    "local:3:0": "내장 AI(60ms)로 전환, 준비돼 있음",
    "local:2:25": "내장 AI(40ms), 0.5초 늦게. 그동안 받아 둔 동작",
    "local:3:25": "내장 AI(60ms), 0.5초 늦게. 그동안 받아 둔 동작",
    "localb:2:25": "내장 AI(40ms), 0.5초 늦게. 그동안 멈춤",
    "localb:3:25": "내장 AI(60ms), 0.5초 늦게. 그동안 멈춤",
}
ORDER = list(LABEL)


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def diff_ci(k1, n1, k0, n0, z=1.96):
    """두 비율의 차이(1 - 0)와 정규근사 95% 신뢰구간, %p."""
    p1, p0 = k1 / n1, k0 / n0
    se = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return 100 * (p1 - p0), 100 * (p1 - p0 - z * se), 100 * (p1 - p0 + z * se)


agg = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, 0])  # 성공, 에피소드, 조기 종료 합, 벗어난 각도 합, 행 수
per_seed = collections.defaultdict(dict)
for r in csv.DictReader(open(args.csv)):
    key = (r["arm"], int(r["L"]))
    n = int(r["episodes"])
    a = agg[key]
    a[0] += int(r["successes"]); a[1] += n; a[2] += float(r["early_term_rate"]) * n
    a[3] += float(r["hold_drift_rad"]); a[4] += 1
    per_seed[key][int(r["seed"])] = int(r["successes"]) / n
times = collections.defaultdict(list)  # 완료 스텝. 실패는 INF
for r in csv.DictReader(open(args.episodes)):
    times[(r["arm"], int(r["L"]))].append(int(r["t_succ"]) if r["success"] == "1" else INF)
for v in times.values():
    v.sort()
n_per = {v[1] for v in agg.values()}
assert len(n_per) == 1, n_per
n_per = n_per.pop()
seeds = sorted({s for d in per_seed.values() for s in d})
Ls = sorted({L for (_, L) in agg if L})


def rate(arm, L):
    k, n = agg[(arm, L)][:2]
    lo, hi = wilson(k, n)
    return 100 * k / n, 100 * lo, 100 * hi


def quant(arm, L, q):
    v = times[(arm, L)]
    t = v[min(int(q * len(v)), len(v) - 1)]
    return None if t >= INF else t * DT


def fmt_t(t):
    return "  -  " if t is None else f"{t:4.2f}초"


# ---------- 표 ----------
print(f"조건당 {n_per:,} 에피소드 (시드 {seeds})")
b = rate("ride", 0)
print(f"\n[끊김 없음] {b[0]:.1f}% [{b[1]:.1f}, {b[2]:.1f}]  완료 시간 중앙값 {fmt_t(quant('ride', 0, .5))} "
      f"(25% {fmt_t(quant('ride', 0, .25))}, 75% {fmt_t(quant('ride', 0, .75))})")
for L in Ls:
    print(f"\n[끊김 {L * DT:g}초]")
    for arm in ORDER:
        if (arm, L) not in agg:
            continue
        y, lo, hi = rate(arm, L)
        a = agg[(arm, L)]
        sd = ", ".join(f"{100 * per_seed[(arm, L)][s]:.1f}" for s in seeds)
        print(f"  {LABEL[arm]:<34} {y:5.1f}% [{lo:4.1f}, {hi:4.1f}] (시드별 {sd})  완료 중앙값 {fmt_t(quant(arm, L, .5))} "
              f"75% {fmt_t(quant(arm, L, .75))}  큐브 떨어뜨림 {100 * a[2] / a[1]:4.1f}%  멈춘 동안 벗어남 {a[3] / a[4]:.3f}rad")

print("\n미리 정한 비교 (성공률 차이 %p, 95% 신뢰구간)")
PAIRS = [("brake", "ride"), ("stop", "ride"), ("local:2:0", "brake"), ("local:3:0", "brake"), ("local:2:0", "ride"),
         ("local:3:0", "ride"), ("local:2:0", "local:2:25"), ("local:2:0", "localb:2:25"), ("local:3:0", "local:3:25"),
         ("local:3:0", "localb:3:25"), ("brake", "localb:2:25"), ("brake", "localb:3:25")]
for L in Ls:
    print(f"  [끊김 {L * DT:g}초]")
    k0, n0 = agg[("ride", 0)][:2]
    d = diff_ci(*agg[("ride", L)][:2], k0, n0)
    print(f"    {'받아 둔 동작을 끝까지 씀 - 끊김 없음':<60} {d[0]:+5.1f} [{d[1]:+5.1f}, {d[2]:+5.1f}]")
    for a1, a0 in PAIRS:
        if (a1, L) in agg and (a0, L) in agg:
            d = diff_ci(*agg[(a1, L)][:2], *agg[(a0, L)][:2])
            t1, t0 = quant(a1, L, .5), quant(a0, L, .5)
            dt = "" if t1 is None or t0 is None else f"  완료 중앙값 차이 {t1 - t0:+.2f}초"
            print(f"    {a1 + ' - ' + a0:<60} {d[0]:+5.1f} [{d[1]:+5.1f}, {d[2]:+5.1f}]{dt}")


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=12, colors=INK2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def look(arm):
    """(색, 채움 여부). 파랑은 내장 AI 가 준비된 로봇(예보로 미리 깨웠거나 늘 켜 둔 경우)."""
    if arm in ("local:2:0", "local:3:0"):
        return KEY, arm == "local:2:0"
    if arm == "brake":
        return INK, True
    return GRAY, arm in ("ride", "localb:2:25", "localb:3:25")


SUB = (f"Isaac Lab Franka 큐브 들기, 액션 청크 정책(0.32초 분량), 작업 중 끊김 한 번, 조건당 {n_per:,} 에피소드(시드 {len(seeds)}개), "
       f"막대는 95% 신뢰구간")

TITLE_TRADEOFF = "긴 끊김에는 멈추는 것이 가장 안전하고, 준비된 내장 AI는 시간을 지킨다"
TITLE_SUCCESS = "끊김이 길어질수록 로봇이 무엇을 하느냐가 성공률을 가른다"
TITLE_ECDF = "멈춘 로봇은 끊긴 만큼 늦게 끝내고, 내장 AI로 넘긴 로봇은 제때 끝내지만 덜 끝낸다"

# ---------- 그림 1: 성공률과 완료 시간 ----------
ROWS = [("ride", 0, "끊김이 없을 때"),
        ("brake", None, "그 자리에 멈춤"),
        ("local:2:0", None, "내장 AI(추론 40ms)로 전환, 준비돼 있음"),
        ("local:3:0", None, "내장 AI(추론 60ms)로 전환, 준비돼 있음"),
        ("localb:2:25", None, "내장 AI(40ms)가 0.5초 늦게 준비, 그동안 멈춤"),
        ("local:2:25", None, "내장 AI(40ms)가 0.5초 늦게 준비, 그동안 받아 둔 동작"),
        ("ride", None, "받아 둔 동작을 끝까지 쓰고 마지막 명령 유지"),
        ("stop", None, "끊기면 직전 명령을 유지")]
panels = [L for L in (50, 100) if L in Ls]
fig, axes = plt.subplots(len(panels), 2, figsize=(14, 4.3 * len(panels) + 1.1), dpi=200, sharey=True, squeeze=False)
fig.patch.set_facecolor(SURFACE)
smin = min(rate(a, L)[1] for L in panels for a, _, _ in ROWS if (a, L) in agg)
for (ax_s, ax_t), L in zip(axes, panels):
    for ax in (ax_s, ax_t):
        style(ax)
        ax.grid(axis="y", visible=False)
    for i, (arm, L_fix, label) in enumerate(ROWS):
        L_ = L if L_fix is None else L_fix
        ypos = len(ROWS) - 1 - i
        ref = L_fix == 0
        color, filled = (GRAY, False) if ref else look(arm)
        kw = dict(color=color, marker="D" if ref else "o", markersize=8 if ref else 10, capsize=4, elinewidth=1.6,
                  markerfacecolor=color if filled else SURFACE, markeredgecolor=color, markeredgewidth=1.8, zorder=3)
        y, lo, hi = rate(arm, L_)
        ax_s.errorbar([y], [ypos], xerr=[[y - lo], [hi - y]], **kw)
        ax_s.annotate(f"{y:.1f}%", (hi, ypos), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=13,
                      color=INK)
        t, t1, t3 = quant(arm, L_, .5), quant(arm, L_, .25), quant(arm, L_, .75)
        ax_t.errorbar([t], [ypos], xerr=[[t - t1], [t3 - t]], **kw)
        ax_t.annotate(f"{t:.2f}초", (t3, ypos), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=13,
                      color=INK)
    ax_s.set_yticks(range(len(ROWS)))
    ax_s.set_yticklabels([r[2] for r in ROWS][::-1], fontsize=13, color=INK)
    ax_s.set_ylim(-0.6, len(ROWS) - 0.4)
    ax_s.set_xlim(5 * math.floor((smin - 2) / 5), 104)
    ax_t.set_xlim(0, 5)
    ax_s.set_title(f"끊김 {L * DT:g}초: 조작 성공률 (%)", loc="left", fontsize=14.5, color=INK, pad=8, fontweight="bold")
    ax_t.set_title(f"끊김 {L * DT:g}초: 목표에 닿기까지 걸린 시간 (초)", loc="left", fontsize=14.5, color=INK, pad=8, fontweight="bold")
fig.suptitle(TITLE_TRADEOFF, x=0.02, y=0.988, ha="left", fontsize=18, color=INK, fontweight="bold")
fig.text(0.02, 0.945, SUB + ". 시간은 중앙값이고 막대는 가운데 절반(25~75%)", fontsize=11, color=INK2, ha="left")
fig.subplots_adjust(left=0.335, right=0.985, top=0.885, bottom=0.04, wspace=0.07, hspace=0.24)
fig.savefig(os.path.join(args.outdir, "blackout_tradeoff.png"), facecolor=SURFACE)
plt.close(fig)


def spread(items, gap):
    """끝 이름표가 겹치지 않게 세로 위치를 벌린다. items: (y, 무엇이든). 위에서부터 gap 이상 떨어지게 한다."""
    out, prev = [], None
    for y, v in sorted(items, key=lambda q: -q[0]):
        y_ = y if prev is None else min(y, prev - gap)
        out.append((y_, v))
        prev = y_
    return out


# ---------- 그림 2: 끊김 길이에 따른 성공률 ----------
GROUPS = [("내장 AI가 없는 로봇", ["brake", "ride", "stop"]),
          ("내장 AI(추론 40ms)로 넘기는 로봇", ["brake", "local:2:0", "local:2:25", "localb:2:25"])]
NAME2 = {"brake": "그 자리에 멈춤", "ride": "받아 둔 동작을 끝까지 씀", "stop": "직전 명령을 유지", "local:2:0": "준비돼 있음",
         "local:2:25": "0.5초 늦게 (그동안 받아 둔 동작)", "localb:2:25": "0.5초 늦게 (그동안 멈춤)"}
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), dpi=200, sharey=True)
fig.patch.set_facecolor(SURFACE)
xs = {L: i for i, L in enumerate(Ls)}
ymin = min(rate(a, L)[1] for _, g in GROUPS for a in g for L in Ls if (a, L) in agg)
y_lo = 10 * math.floor((ymin - 2) / 10)
for ax, (title, arms) in zip(axes, GROUPS):
    style(ax)
    base = rate("ride", 0)[0]
    ax.plot([-0.25, len(Ls) - 1], [base, base], color=GRAY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ends = [(base + 0.9, ("끊김이 없을 때", base, INK2))]
    for arm in arms:
        pts = [(xs[L],) + rate(arm, L) for L in Ls if (arm, L) in agg]
        color, filled = look(arm)
        x = [q[0] for q in pts]; y = [q[1] for q in pts]
        ax.errorbar(x, y, yerr=[[q[1] - q[2] for q in pts], [q[3] - q[1] for q in pts]], color=color, marker="o", markersize=8,
                    linewidth=2, capsize=3, elinewidth=1.3, markerfacecolor=color if filled else SURFACE, markeredgewidth=1.6,
                    zorder=4 if color != GRAY else 3)
        ends.append((y[-1], (NAME2[arm], y[-1], INK)))
    for y_, (name, val, col) in spread(ends, (101.5 - y_lo) * 0.052):
        ax.annotate(f"{name} {val:.1f}%", (len(Ls) - 1, y_), xytext=(14, 0), textcoords="offset points", fontsize=11.5, color=col,
                    va="center")
    ax.set_xticks(range(len(Ls)))
    ax.set_xticklabels([f"{L * DT:g}초" for L in Ls])
    ax.set_xlim(-0.25, len(Ls) - 1 + 2.75)
    ax.set_ylim(y_lo, 101.5)
    ax.set_xlabel("끊김 길이", fontsize=13, color=INK, labelpad=6, x=(len(Ls) - 1 + 0.25) / (len(Ls) - 1 + 3.0) / 2)
    ax.set_title(title, loc="left", fontsize=15, color=INK, pad=8, fontweight="bold")
    ax.grid(visible=False)  # 이름표 자리까지 격자가 지나가지 않게 직접 긋는다
    for yt in range(y_lo, 101, 5):
        ax.plot([-0.25, len(Ls) - 1], [yt, yt], color=GRID, linewidth=1, zorder=0)
axes[0].set_ylabel("조작 성공률 (%)", fontsize=13, color=INK, labelpad=6)
fig.suptitle(TITLE_SUCCESS, x=0.02, y=0.985, ha="left", fontsize=18, color=INK, fontweight="bold")
fig.text(0.02, 0.92, SUB, fontsize=11, color=INK2, ha="left")
fig.subplots_adjust(left=0.06, right=0.985, top=0.83, bottom=0.11, wspace=0.05)
fig.savefig(os.path.join(args.outdir, "blackout_success.png"), facecolor=SURFACE)
plt.close(fig)

# ---------- 그림 3: 시간에 따른 누적 완료 비율 ----------
ECDF = [("brake", "그 자리에 멈춤"), ("local:2:0", "내장 AI(40ms), 준비돼 있음"), ("localb:2:25", "내장 AI(40ms), 0.5초 늦게"),
        ("ride", "받아 둔 동작을 끝까지 씀")]
fig, axes = plt.subplots(1, len(panels), figsize=(14, 6.2), dpi=200, sharey=True, squeeze=False)
fig.patch.set_facecolor(SURFACE)
T = 250


def curve(arm, L_):
    v = times[(arm, L_)]
    out, j = [], 0
    for t in range(T + 1):
        while j < len(v) and v[j] <= t:
            j += 1
        out.append(100 * j / len(v))
    return out


tt = [t * DT for t in range(T + 1)]
for ax, L in zip(axes[0], panels):
    style(ax)
    c0 = curve("ride", 0)
    ax.plot(tt, c0, color=GRAY, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2)
    ends = [(c0[-1] + 2.5, ("끊김이 없을 때", c0[-1], INK2))]
    for arm, name in ECDF:
        color, _ = look(arm)
        color = LIGHT if arm == "ride" else color
        c = curve(arm, L)
        ax.plot(tt, c, color=color, linewidth=2.6 if color in (KEY, INK) else 2.2, zorder=4 if color in (KEY, INK) else 3)
        ends.append((c[-1], (name, c[-1], INK)))
    for y_, (name, val, col) in spread(ends, 5.4):
        ax.annotate(f"{name} {val:.1f}%", (5, y_), xytext=(10, 0), textcoords="offset points", fontsize=11.5, color=col, va="center")
    ax.set_title(f"끊김 {L * DT:g}초", loc="left", fontsize=15, color=INK, pad=8, fontweight="bold")
    ax.set_xlabel("에피소드 시작 뒤 지난 시간 (초)", fontsize=13, color=INK, labelpad=6, x=5 / 8.1 / 2)
    ax.set_xticks(range(6))
    ax.set_xlim(0, 8.1)
    ax.set_ylim(0, 104)
    ax.grid(visible=False)
    for yt in range(0, 101, 20):
        ax.plot([0, 5], [yt, yt], color=GRID, linewidth=1, zorder=0)
    for xt in range(1, 6):
        ax.plot([xt, xt], [0, 100], color=GRID, linewidth=1, zorder=0)
axes[0][0].set_ylabel("목표에 닿은 에피소드의 누적 비율 (%)", fontsize=13, color=INK, labelpad=6)
fig.suptitle(TITLE_ECDF, x=0.02, y=0.985, ha="left", fontsize=18, color=INK, fontweight="bold")
fig.text(0.02, 0.92, SUB.replace(", 막대는 95% 신뢰구간", ""), fontsize=11, color=INK2, ha="left")
fig.subplots_adjust(left=0.06, right=0.985, top=0.83, bottom=0.11, wspace=0.05)
fig.savefig(os.path.join(args.outdir, "blackout_ecdf.png"), facecolor=SURFACE)
print("\nsaved", args.outdir)
