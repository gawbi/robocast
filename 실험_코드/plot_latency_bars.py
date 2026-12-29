"""로봇 AI(π0)를 어디서 돌리느냐에 따른 응답 지연 막대 그래프.

수치 출처: A. Agouzoul, "Understanding Asynchronous Inference Methods for Vision-Language-Action Models",
arXiv:2605.08168 (2026), 표 1 에서 6개 항목 발췌.
실행: ~/isaaclab_ws/venv/bin/python plot_latency_bars.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
SURFACE, INK, INK2, GRID, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"

rows = [("데이터센터 GPU (통신 없음)", 3.2), ("엣지 서버와 Wi-Fi 7", 8.4), ("엣지 서버와 5G", 27.8),
        ("로봇 내장 컴퓨터 (Jetson Thor)", 52.6), ("엣지 서버와 4G", 73.0), ("느린 클라우드와 4G", 273.4)]
for bare in (False, True):
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    names, vals = [r[0] for r in rows][::-1], [r[1] for r in rows][::-1]
    ax.barh(names, vals, height=0.55, color=[ORANGE if "내장" in n else BLUE for n in names], zorder=3)
    for y, v in enumerate(vals):
        ax.text(v + 4, y, f"{v:.1f} ms", va="center", ha="left", fontsize=16, color=INK)
    ax.set_xlim(0, 320)
    ax.tick_params(axis="y", labelsize=16, colors=INK, length=0)
    ax.tick_params(axis="x", labelsize=13, colors=INK2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=1); ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    if bare:
        fig.subplots_adjust(left=0.34, right=0.97, top=0.96, bottom=0.08)
        out = "results/latency_by_placement_bare.png"
    else:
        fig.suptitle("같은 로봇 AI도 어디서 돌리느냐에 따라 응답 시간이 다르다", x=0.03, y=0.97, ha="left", fontsize=20,
                     color=INK, fontweight="bold")
        ax.set_title("로봇 AI 모델 π0의 응답 지연 추정치 (주황은 로봇에 싣는 경우)", loc="left", fontsize=13, color=INK2, pad=10, x=-0.5)
        fig.subplots_adjust(left=0.34, right=0.97, top=0.82, bottom=0.08)
        out = "results/latency_by_placement.png"
    fig.savefig(out, facecolor=SURFACE); plt.close(fig)
    print("saved", out)
