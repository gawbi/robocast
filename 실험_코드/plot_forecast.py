"""예보 효과 실험 그래프와 표.

  results/forecast/forecast_effect.png   통신 조건마다 로봇 종류별 성공률 (95% Wilson 신뢰구간)

실행: ~/isaaclab_ws/venv/bin/python plot_forecast.py [--csv CSV] [--K 3]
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
p.add_argument("--csv", default="results/forecast/final_forecast.csv")
p.add_argument("--K", type=int, default=3, help="본 실험의 요청 주기")
p.add_argument("--out", default="results/forecast/forecast_effect.png")
args = p.parse_args()

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False
SURFACE, INK, INK2, GRID, GRAY, KEY = "#fafafa", "#0b0b0b", "#5c5c5c", "#e2e2e2", "#8a8a8a", "#2458F2"


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


agg = collections.defaultdict(lambda: [0, 0])
per_seed = collections.defaultdict(dict)
diag = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(args.csv)):
    key = (r["arm"], int(r["K"]), int(r["L"]), int(r["M"]))
    agg[key][0] += int(r["successes"]); agg[key][1] += int(r["episodes"])
    per_seed[key][int(r["seed"])] = int(r["successes"]) / int(r["episodes"])
    for c in ("req_per_step", "down_frac", "mean_age", "mean_age_down"):
        diag[key][c].append(float(r[c]))
n_per = {v[1] for v in agg.values()}
assert len(n_per) == 1, n_per
n_per = n_per.pop()
seeds = sorted({s for d in per_seed.values() for s in d})
nets = sorted({(L, M) for (_, K, L, M) in agg if K == args.K and L}, key=lambda t: (-t[1], t[0]))

K = args.K
ROWS = [("naive", K, "지연을 모르는 로봇"),
        ("stamp", K, "스스로 재는 로봇"),
        ("stamp_extra", K, "스스로 재는 로봇 + 아무 때나 추가 요청"),
        ("fore_pr", K, "예보를 받는 로봇 (논문 수준의 예보)"),
        ("fore", K, "예보를 받는 로봇 (완벽한 예보)"),
        ("stamp", 1, "참고: 매 스텝 요청할 수 있을 때")]


def rate(arm, k_, L, M):
    k, n = agg[(arm, k_, L, M)]
    lo, hi = wilson(k, n)
    return 100 * k / n, 100 * lo, 100 * hi


def net_name(L, M):
    return "끊김 없음" if not L else f"끊김 {L * 20}ms, 평균 {M * 20 / 1000:g}초에 한 번"


# ---------- 표 ----------
print(f"조건당 {n_per:,} 에피소드 (시드 {seeds}), 요청 주기 K={K} ({K * 20}ms)")
for L, M in [(0, 0)] + nets:
    print(f"\n[{net_name(L, M)}]")
    base = per_seed.get(("stamp", K, L, M), {})
    for arm, k_, label in ROWS:
        if (arm, k_, L, M) not in agg:
            continue
        y, lo, hi = rate(arm, k_, L, M)
        d = diag[(arm, k_, L, M)]
        m = lambda c: sum(d[c]) / len(d[c])
        diff = ", ".join(f"{100 * (per_seed[(arm, k_, L, M)][s] - base[s]):+.1f}" for s in seeds) if base else ""
        print(f"  {label:<28} {y:5.1f}% [{lo:4.1f}, {hi:4.1f}]  스스로 재는 로봇과의 차이(시드별 %p): {diff:<18} "
              f"요청/스텝 {m('req_per_step'):.3f}  끊긴 스텝 {100 * m('down_frac'):.1f}%  청크 나이 {m('mean_age'):.2f}"
              f" (끊긴 동안 {m('mean_age_down'):.2f})")

# ---------- 그래프: 통신 조건마다 한 칸, 로봇 종류는 세로축에 직접 적는다 ----------
vals = [rate(a, k_, L, M)[1] for L, M in nets for a, k_, _ in ROWS if (a, k_, L, M) in agg]
x_min = max(0, 10 * math.floor((min(vals) - 4) / 10))
fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6), dpi=200, sharex=True, sharey=True)
fig.patch.set_facecolor(SURFACE)
for ax, (L, M) in zip(axes.flat, nets):
    ax.set_facecolor(SURFACE)
    rows = [r for r in ROWS if (r[0], r[1], L, M) in agg]
    for i, (arm, k_, label) in enumerate(rows):
        y, lo, hi = rate(arm, k_, L, M)
        ypos = len(rows) - 1 - i
        color = KEY if arm.startswith("fore") else (INK if (arm, k_) == ("stamp", K) else GRAY)
        hollow = (arm, k_) == ("stamp", 1)
        ax.errorbar([y], [ypos], xerr=[[y - lo], [hi - y]], color=color, marker="o", markersize=9, capsize=4, elinewidth=1.6,
                    markerfacecolor=SURFACE if hollow else color, markeredgecolor=color, markeredgewidth=1.6, zorder=3)
        ax.annotate(f"{y:.1f}%", (hi, ypos), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=13,
                    color=INK)
    ref = rate("stamp", K, L, M)[0]
    ax.axvline(ref, color=GRID, linewidth=1.2, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows][::-1], fontsize=13, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(x_min, 104)
    ax.set_title(net_name(L, M), loc="left", fontsize=15, color=INK, pad=8, fontweight="bold")
    ax.tick_params(axis="x", labelsize=12, colors=INK2, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
for ax in axes[1]:
    ax.set_xlabel("조작 성공률 (%)", fontsize=14, color=INK, labelpad=6)
fig.suptitle("통신이 잠깐씩 끊길 때, 예보로 얻는 성공률 차이는 1%p 안팎이다", x=0.02, y=0.985, ha="left", fontsize=19,
             color=INK, fontweight="bold")
fig.text(0.02, 0.928, f"Isaac Lab Franka 큐브 들기, 액션 청크 정책, {K * 20}ms마다 새 동작 묶음 요청, 조건당 {n_per:,} 에피소드"
         f"(시드 {len(seeds)}개), 막대는 95% 신뢰구간, 세로선은 스스로 재는 로봇", fontsize=11.5, color=INK2, ha="left")
fig.subplots_adjust(left=0.27, right=0.975, top=0.86, bottom=0.09, wspace=0.12, hspace=0.3)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
fig.savefig(args.out, facecolor=SURFACE)
print("\nsaved", args.out)
