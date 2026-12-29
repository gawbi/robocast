"""2장(발표자 정리본 3쪽)의 지연 비교 영상에 손 높이 그래프를 붙인 판을 만든다.

지연을 모르는 로봇이 출렁이는 장면만 보면 오류처럼 보여서, 같은 장면 아래에 "상품 위 손 높이"를 실시간으로 그린다.
장면과 높이는 모두 make_demo_clips.py 가 쓰는 시뮬레이션 기록(lc_delay0, lc_delay_unknown 의 frames 와 result.json 의 trace)
그대로이고 새로 만들거나 고친 값은 없다. 쓰는 법: DEMO_SET=logistics <PIL 이 있는 파이썬> make_delay_graph_clip.py [결과 폴더]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("DEMO_SET", "logistics")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_demo_clips as M  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

W, H, IH, FPS = 1440, 810, 468, 25
PW = W // 2
CROP = (307, 52)                       # 원본 1280x720 에서 잘라 낼 자리의 왼쪽 위
CH = 512
CW = round(CH * PW / IH)
BLUE, RED, INK, GRAY, GRID = (43, 89, 242), (229, 72, 77), (15, 23, 42), (71, 85, 105), (226, 232, 240)
ZMAX = 0.35                            # 세로축 위끝(m)
F40, F34, F26, F24 = M.font(40), M.font(32), M.font(26), M.font(24)
PANELS = [dict(dir=M.S["d0"], label="지연 없음", color=BLUE, note="곧게 내려가 집습니다", at=62),
          dict(dir=M.S["unk"], label="통신 지연 " + M.S["delay"], color=RED, note="늦은 명령으로 고치다, 자꾸 지나칩니다", at=80)]


def main(out):
    res = []
    for p in PANELS:
        with open(os.path.join(M.V, p["dir"], "result.json"), encoding="utf-8") as f:
            r = json.load(f)
        p["z"] = [e[2] - o[2] for e, o in zip(r["trace"]["ee"], r["trace"]["obj"])]
        res.append(r)
    assert len({(r["seed"], r["policy"]) for r in res}) == 1
    t_end = max(r["t_succ"] + M.AFTER if r["success"] else r["ended_step"] for r in res)
    steps = [0] * 20 + list(range(t_end + 1)) + [t_end] * 45
    tmp = tempfile.mkdtemp(prefix="clipg_")
    for j, step in enumerate(steps):
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        for i, (p, r) in enumerate(zip(PANELS, res)):
            x = i * PW
            k = min(step, r["frames"] - 1)
            im = Image.open(os.path.join(M.V, p["dir"], "frames", f"f{k:04d}.{r.get('fmt', 'png')}")).convert("RGB")
            im = im.crop((CROP[0], CROP[1], CROP[0] + CW, CROP[1] + CH)).resize((PW, IH), Image.LANCZOS)
            img.paste(im, (x, 0))
            g = r["goal_px"][r["cams"][0]]
            M.goal_label(d, x + (g[0] - CROP[0]) * IH / CH, (g[1] - CROP[1]) * IH / CH, F24)
            M.text_at(d, x + 36, IH + 14, 60, p["label"], F40, INK)
            if r["success"] and step >= r["t_succ"]:
                M.chip(d, x + PW - 36, IH + 16, "집음", (BLUE, (255, 255, 255)), F34, right=True, outline=BLUE)
            elif not r["success"] and step >= r["ended_step"] - 1:
                M.chip(d, x + PW - 36, IH + 16, "놓침", (RED, (255, 255, 255)), F34, right=True, outline=RED)
            # 그래프
            gx0, gx1, gy0, gy1 = x + 112, x + PW - 36, IH + 92, H - 36
            px = lambda s: gx0 + (gx1 - gx0) * s / t_end          # noqa: E731
            py = lambda z: gy1 - (gy1 - gy0) * z / ZMAX           # noqa: E731
            for z, t in ((0.0, "상품"), (0.1, "10cm"), (0.2, "20cm"), (0.3, "30cm")):
                d.line([gx0, py(z), gx1, py(z)], fill=INK if z == 0 else GRID, width=3 if z == 0 else 2)
                d.text((gx0 - 14, py(z)), t, font=F24, fill=INK if z == 0 else GRAY, anchor="rm")
            n = min(step, len(p["z"]) - 1) + 1
            pts = [(px(s), py(p["z"][s])) for s in range(n)]
            if len(pts) > 1:
                d.line(pts, fill=p["color"], width=7, joint="curve")
            cx, cy = pts[-1]
            d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=p["color"])
            tw = d.textlength(p["note"] if step >= p["at"] else "상품 위 손 높이", font=F26)
            d.rectangle([gx1 - tw - 12, IH + 92, gx1, IH + 130], fill=(255, 255, 255))
            d.text((gx1, IH + 96), p["note"] if step >= p["at"] else "상품 위 손 높이", font=F26,
                   fill=p["color"] if step >= p["at"] else GRAY, anchor="rt")
            if i:
                d.rectangle([x - 1, 0, x + 1, H], fill=(255, 255, 255))
                d.line([x, IH + 20, x, H - 24], fill=GRID, width=2)
        M.chip(d, W - 18, 18, "0.5배속", "white", M.F_SPEED, right=True)
        img.save(os.path.join(tmp, f"f{j:04d}.png"))
    os.makedirs(out, exist_ok=True)
    mp4 = os.path.join(out, "2장_지연_비교_그래프.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", mp4], check=True)
    shutil.copy(os.path.join(tmp, f"f{len(steps) - 1:04d}.png"), mp4[:-4] + "_정지화면.png")
    shutil.rmtree(tmp)
    print(mp4, len(steps) / FPS, "초")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else M.OUT)
