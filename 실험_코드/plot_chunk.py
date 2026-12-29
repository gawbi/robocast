"""액션 청크 정책 실험 그래프 두 장을 그린다.

  1) results/chunk/chunk_delay_vs_success.png  지연을 모르는 로봇과 아는 로봇의 지연-성공률
  2) results/chunk/chunk_wrong_delay.png       지연을 하나의 값으로 가정한 로봇과 실제 값을 아는 로봇의 성공률

실행: ~/isaaclab_ws/venv/bin/python plot_chunk.py [--main CSV] [--grid CSV] [--bare]
시드별 행을 합쳐(성공 수 / 에피소드 수) 비율과 95% Wilson 신뢰구간을 다시 계산한다.
--bare 는 제목 없는 판을 함께 저장한다(다른 도구에서 제목을 따로 얹을 때).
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
p.add_argument("--main", default="results/chunk/final_chunk.csv")
p.add_argument("--grid", default="results/chunk/final_mismatch.csv")
p.add_argument("--out_dir", default="results/chunk")
p.add_argument("--bare", action="store_true")
p.add_argument("--mono", action="store_true", help="무채색 판 (파일명에 _mono 가 붙는다)")
p.add_argument("--key", default=None, help="무채색 바탕에 강조선 하나만 이 색으로 (예: '#2458F2', 파일명에 _key 가 붙는다)")
args = p.parse_args()

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, MUTED = "#2a78d6", "#eb6834", "#b9c4d0"
FIXED = ["#9aa3ad", "#6f7882", "#474e57"]
SUF = ""
if args.mono or args.key:
    SURFACE, INK2, GRID = "#fafafa", "#5c5c5c", "#e2e2e2"
    BLUE, ORANGE, FIXED, SUF = "#a0a0a0", "#111111", ["#c2c2c2", "#9a9a9a", "#6e6e6e"], "_mono"
FIXED_LS = "--"
if args.key:
    ORANGE, SUF = args.key, "_key"
    FIXED, FIXED_LS = ["#86cfbd", "#2f9e87", "#0d6657"], "-"  # 고정 가정 20/40/60ms: 옅은 청록에서 짙은 청록으로


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def load(path):
    agg, seeds = collections.defaultdict(lambda: [0, 0]), set()
    for r in csv.DictReader(open(path)):
        a = agg[(r["adapt_c"].split(":")[1], int(r["delay_ms"]))]
        a[0] += int(r["successes"]); a[1] += int(r["episodes"])
        seeds.add(r["seed"])
    n_per = {v[1] for v in agg.values()}
    assert len(n_per) == 1, n_per
    return agg, n_per.pop(), len(seeds)


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylim(-3, 108)
    ax.tick_params(labelsize=16, colors=INK2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


# ---------- 1) 지연을 모르는 로봇과 아는 로봇 ----------
agg, n_per, n_seed = load(args.main)
delays = sorted({d for _, d in agg})
for bare in ([False, True] if args.bare else [False]):
    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    pts = {}
    for key, label, color, marker in (("0", "지연을 모르는 로봇", BLUE, "o"), ("true", "지연을 아는 로봇", ORANGE, "s")):
        y, lo, hi = [], [], []
        for d in delays:
            k, n = agg[(key, d)]
            l, h = wilson(k, n)
            y.append(100 * k / n); lo.append(100 * (k / n - l)); hi.append(100 * (h - k / n))
        pts[key] = dict(zip(delays, y))
        ax.errorbar(delays, y, yerr=[lo, hi], color=color, marker=marker, markersize=9, linewidth=2.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=4, elinewidth=1.5, label=label, zorder=3)
    for d in (40, 60):  # 차이가 큰 구간에만 값을 직접 적는다
        ax.annotate(f"{pts['0'][d]:.0f}%", (d, pts["0"][d]), xytext=(-7, -5), textcoords="offset points",
                    ha="right", va="top", fontsize=17, color=INK)
        ax.annotate(f"{pts['true'][d]:.0f}%", (d, pts["true"][d]), xytext=(8, 5), textcoords="offset points",
                    ha="left", va="bottom", fontsize=17, color=INK)
    ax.set_xlabel("통신 지연 (ms)", fontsize=19, color=INK, labelpad=8)
    ax.set_ylabel("조작 성공률 (%)", fontsize=19, color=INK, labelpad=8)
    ax.set_xticks(delays); ax.set_xticklabels([str(d) for d in delays]); ax.set_xlim(-8, 208)
    ax.legend(fontsize=18, frameon=False, loc="upper right", labelcolor=INK, handlelength=2.2)
    if bare:
        fig.subplots_adjust(left=0.10, right=0.97, top=0.96, bottom=0.14)
        out = os.path.join(args.out_dir, f"chunk_delay_vs_success{SUF}_bare.png")
    else:
        fig.suptitle(f"지연을 알면 40ms에서 성공률이 {pts['0'][40]:.0f}%에서 {pts['true'][40]:.0f}%로 오른다",
                     x=0.10, y=0.975, ha="left", fontsize=22, color=INK, fontweight="bold")
        ax.set_title(f"Isaac Lab Franka 큐브 들기, 액션 청크 정책, 조건당 {n_per:,} 에피소드(시드 {n_seed}개), 오차 막대는 95% 신뢰구간",
                     loc="left", fontsize=13, color=INK2, pad=12)
        fig.subplots_adjust(left=0.10, right=0.97, top=0.84, bottom=0.14)
        out = os.path.join(args.out_dir, f"chunk_delay_vs_success{SUF}.png")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print("saved", out, {k: {d: round(v, 1) for d, v in q.items()} for k, q in pts.items()})

# ---------- 2) 지연을 하나의 값으로 가정한 로봇과 실제 값을 아는 로봇 ----------
if os.path.exists(args.grid):
    agg, n_per, n_seed = load(args.grid)
    actual = [d for d in sorted({d for _, d in agg}) if d <= 100]
    rate = lambda believed_steps, d: 100 * agg[(str(believed_steps), d)][0] / agg[(str(believed_steps), d)][1]
    lines = [("지연이 없다고 가정", lambda d: rate(0, d), BLUE, "o", "-", 2.5),
             ("늘 20ms로 가정", lambda d: rate(1, d), FIXED[0], "v", FIXED_LS, 2.2),
             ("늘 40ms로 가정", lambda d: rate(2, d), FIXED[1], "D", FIXED_LS, 2.2),
             ("늘 60ms로 가정", lambda d: rate(3, d), FIXED[2], "^", FIXED_LS, 2.2),
             ("실제 지연을 앎", lambda d: rate(d // 20, d), ORANGE, "s", "-", 3.2)]
    for bare in ([False, True] if args.bare else [False]):
        fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
        fig.patch.set_facecolor(SURFACE)
        style(ax)
        for label, fn, color, marker, ls, lw in lines:
            ax.plot(actual, [fn(d) for d in actual], color=color, marker=marker, markersize=9, linewidth=lw, linestyle=ls,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=4 if color == ORANGE else 3)
        ax.annotate(f"{rate(2, 0):.0f}%", (0, rate(2, 0)), xytext=(8, 4), textcoords="offset points", ha="left", va="bottom",
                    fontsize=16, color=INK)
        ax.annotate(f"{rate(0, 40):.0f}%", (40, rate(0, 40)), xytext=(-7, -5), textcoords="offset points", ha="right", va="top",
                    fontsize=16, color=INK)
        ax.set_xlabel("실제 통신 지연 (ms)", fontsize=19, color=INK, labelpad=8)
        ax.set_ylabel("조작 성공률 (%)", fontsize=19, color=INK, labelpad=8)
        ax.set_xticks(actual); ax.set_xticklabels([str(d) for d in actual]); ax.set_xlim(-6, 106)
        ax.legend(fontsize=17, frameon=False, loc="upper right", labelcolor=INK, handlelength=2.4, bbox_to_anchor=(1.0, 1.0))
        if bare:
            fig.subplots_adjust(left=0.10, right=0.97, top=0.96, bottom=0.14)
            out = os.path.join(args.out_dir, f"chunk_wrong_delay{SUF}_bare.png")
        else:
            fig.suptitle("지연을 하나의 값으로 가정해 둔 로봇은 어딘가에서 무너진다", x=0.10, y=0.975, ha="left", fontsize=22, color=INK,
                         fontweight="bold")
            ax.set_title(f"같은 액션 청크 정책, 로봇이 믿는 지연만 다르게 함. 조건당 {n_per:,} 에피소드(시드 {n_seed}개)",
                         loc="left", fontsize=13, color=INK2, pad=12)
            fig.subplots_adjust(left=0.10, right=0.97, top=0.84, bottom=0.14)
            out = os.path.join(args.out_dir, f"chunk_wrong_delay{SUF}.png")
        fig.savefig(out, facecolor=SURFACE)
        plt.close(fig)
        print("saved", out)
