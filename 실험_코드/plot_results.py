"""final_sweep.csv 를 읽어 지연-성공률 그래프(슬라이드용 PNG)를 그린다.

실행: ~/isaaclab_ws/venv/bin/python plot_results.py
시드별 행을 합쳐(성공 수 / 에피소드 수) 비율과 95% Wilson 신뢰구간을 다시 계산한다.
"""
import collections
import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"none": ("보정 없음", "#2a78d6", "o"), "adapt": ("앞당김 보정 있음", "#eb6834", "s")}


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


agg = collections.defaultdict(lambda: [0, 0])
seeds = set()
for r in csv.DictReader(open("results/final_sweep.csv")):
    a = agg[(r["mode"], int(r["delay_ms"]))]
    a[0] += int(r["successes"])
    a[1] += int(r["episodes"])
    seeds.add(r["seed"])
delays = sorted({d for _, d in agg})
n_per = {v[1] for v in agg.values()}
assert len(n_per) == 1, n_per
n_per = n_per.pop()

fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)
pts = {}
for mode, (label, color, marker) in SERIES.items():
    y, lo, hi = [], [], []
    for d in delays:
        k, n = agg[(mode, d)]
        l, h = wilson(k, n)
        y.append(100 * k / n)
        lo.append(100 * (k / n - l))
        hi.append(100 * (h - k / n))
    pts[mode] = dict(zip(delays, y))
    ax.errorbar(delays, y, yerr=[lo, hi], color=color, marker=marker, markersize=9, linewidth=2.5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=4, elinewidth=1.5, label=label, zorder=3)

# 차이가 가장 큰 구간에만 값을 직접 적는다 (글자는 잉크색, 식별은 옆의 선과 범례가 맡는다)
for d, dx_none, dx_adapt in ((40, -6, 6), (60, -6, 6)):
    ax.annotate(f"{pts['none'][d]:.0f}%", (d, pts["none"][d]), xytext=(dx_none, -4), textcoords="offset points",
                ha="right", va="top", fontsize=17, color=INK)
    ax.annotate(f"{pts['adapt'][d]:.0f}%", (d, pts["adapt"][d]), xytext=(dx_adapt, 6), textcoords="offset points",
                ha="left", va="bottom", fontsize=17, color=INK)

ax.set_xlabel("주입한 액션 지연 (ms)", fontsize=19, color=INK, labelpad=8)
ax.set_ylabel("조작 성공률 (%)", fontsize=19, color=INK, labelpad=8)
ax.set_xticks(delays)
ax.set_xticklabels([str(d) for d in delays])
ax.set_yticks(range(0, 101, 20))
ax.set_ylim(-3, 105)
ax.set_xlim(-8, 208)
ax.tick_params(labelsize=16, colors=INK2, length=0)
ax.grid(axis="y", color=GRID, linewidth=1)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(fontsize=18, frameon=False, loc="upper right", labelcolor=INK, handlelength=2.2)
fig.suptitle(f"지연 40ms에서 조작 성공률이 {pts['none'][0]:.0f}% → {pts['none'][40]:.0f}%로 떨어진다", x=0.10, y=0.975, ha="left", fontsize=22, color=INK, fontweight="bold")
ax.set_title(f"Isaac Lab Franka 큐브 들기, 조건당 {n_per:,} 에피소드(시드 {len(seeds)}개), 오차 막대는 95% 신뢰구간",
             loc="left", fontsize=13.5, color=INK2, pad=12)
fig.subplots_adjust(left=0.10, right=0.97, top=0.84, bottom=0.14)
fig.savefig("results/delay_vs_success.png", facecolor=SURFACE)
print("saved results/delay_vs_success.png", {m: {d: round(v, 1) for d, v in p.items()} for m, p in pts.items()})
