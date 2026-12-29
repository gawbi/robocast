"""찍어 둔 장면을 나란히 붙이고 자막을 넣어 발표용 영상을 만든다.

render_conveyor.py 의 결과 폴더(frames/ 와 result.json)를 읽는다. 어느 장면 묶음을 쓸지는 SETS 에서 고른다(환경 변수 DEMO_SET). Isaac 은 쓰지 않고 PIL 과 ffmpeg 만 쓴다.
  2장: 지연 없음 | 통신 지연 0.04초 (지연을 모르는 로봇)
  7장: 그 자리에 멈춤 | 예보 없이 전환 | 예보 받고 전환 (같은 순간에 시작된 같은 2초 끊김)
자막에 쓰는 시점(끊김 시작, 내장 AI 의 첫 동작, 목표에 닿은 스텝, 에피소드가 끝난 스텝)은 모두 result.json 의 값이다.
"집음"은 부품이 목표 2cm 안에 처음 들어온 스텝부터, "놓침"은 에피소드가 실패로 끝난 스텝부터 띄운다.
영상은 반복 재생에 맞춰 첫 장면 1초, 본편, 마지막 장면 1.5초로 짠다. 0.5배속(스텝마다 한 장)과 실제 속도 두 가지를 낸다.

실행:
  ~/isaaclab_ws/venv/bin/python make_demo_clips.py
결과:
  본선/영상/2장_지연_비교.mp4, 7장_끊김_비교.mp4 (0.5배속), 같은 이름에 _실제속도 가 붙은 것
  본선/ppt/robocast_final_20261207/images/clip_delay_poster.png, clip_blackout_poster.png (영상 자리에 놓는 정지 화면)
"""
import json
import os
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
# 장면 묶음. 폴더 이름, 화면의 낱말, 화면에 적는 숫자를 한곳에 둔다. 숫자는 results/README.md 의 표에서 옮긴 것이다.
SETS = {
    # 공장 꾸밈과 기어(12월 7일 저녁 판). 강화학습 전문가를 흉내 낸 묶음 정책(results/conveyor)의 장면과 숫자다. 다시 만들 때만 쓴다
    "factory": dict(
        video="results/conveyor/video", out="본선/영상/이전_공장판", poster=False,
        d0="line_delay0", unk="line_delay40_unknown", known="line_delay40_known",
        brake="line_blackout_brake", local="line_blackout_local", fore="line_blackout_fore",
        hd0="line_hd_delay0", hd_unk="line_hd_delay40_unknown", stills="line_stills", close_frame=4,
        delay="0.04초", item="기어", part="부품", scene="공장 배경", goal=False,
        n_d0="99.8%", n_unk="3.3%", n_known="89.0%", n_brake="58.2%", n_local="76.1%", n_fore="95.4%", gain="+19%p",
    ),
    # 물류 센터 꾸밈과 상품 집기. 추종 집기 전문가를 흉내 낸 ACT(results/conveyor_act)의 장면과 숫자다.
    # delay 와 n_* 는 최종 측정(stage3_final.sh, 12월 7일 22시 20분 종료)의 값이고 results/README.md 의
    # "추종 집기 정책 실험" 결과 표에서 옮겼다. 영상에 쓰는 지연(0.06초)은 미리 정한 규칙으로 정해진 값이다(conveyor_act/demo_delay.txt).
    # 이 정책에서는 예보 받음과 예보 없음이 둘 다 100%라서 "예보만의 효과" 딱지를 띄우지 않고(gain 을 비움) 끊김 장면의 글도 바꿨다.
    # 완성본(공장 판)의 영상과 그림을 덮어쓰지 않도록 결과 폴더와 정지 화면 폴더를 따로 둔다.
    "logistics": dict(
        video="results/conveyor_act/video", out="본선/영상/물류판", poster=True,
        poster_dir="본선/ppt/robocast_logistics_20261207/images",
        d0="lc_delay0", unk="lc_delay_unknown", known="lc_delay_known",
        brake="lc_blackout_brake", local="lc_blackout_local", fore="lc_blackout_fore",
        hd0="lc_hd_delay0", hd_unk="lc_hd_delay_unknown", stills="lc_stills", close_frame=5,
        delay="0.06초", item="상품", obj_josa="을", part="상품", scene="물류 센터 배경", goal=True,
        open_caption="이동형 로봇팔이 컨베이어 위로 흘러오는 상품을 집어 목표 위치로 옮깁니다.",
        # 첫 장면의 제목과 아이디어 장면의 SDK 설명(12월 9일 밤): 발표 자료 2장 대본과 3장에 맞췄다. 지금 상용 물류 로봇의 두뇌는
        # 대부분 로봇 안에 있으므로 "요즘 로봇은 두뇌를 몸 밖에 둡니다"라고 하지 않는다(공부자료 20절)
        open_title="로봇의 두뇌(AI)를 몸 밖에 두는 곳이 생겼습니다", open_sub="이 로봇의 두뇌는 엣지 서버에 있고, 동작 명령은 무선으로 내려옵니다.",
        idea_sdk="엣지의 큰 AI와 로봇 안의 작은 AI가 예보에 맞춰 일을 나눕니다",
        n_d0="100.0%", n_unk="0.0%", n_known="100.0%", n_brake="48.6%", n_local="100.0%", n_fore="100.0%", gain="",
        blackout_caption="멈춘 로봇은 놓치고, 내장 AI로 넘긴 로봇은 집습니다",
        # 사업 장면의 시장 숫자(12월 9일): "104개소의 절반이 로봇을 쓴다"를 4분의 1로 낮춘 값. 발표 자료 8장과 같다(공부자료 20절)
        biz_sam="유효 시장 연 7.6억 원", biz_grow="확장하면 179억 원",
    ),
}
SET = os.environ.get("DEMO_SET", "factory")  # make_demo_film.py 의 --set 도 이 값을 바꾼다
S = SETS[SET]
V = os.path.join(ROOT, *S["video"].split("/"))
OUT = os.path.join(ROOT, *S["out"].split("/"))
POSTER = os.path.join(ROOT, *S.get("poster_dir", "본선/ppt/robocast_final_20261207/images").split("/"))
W, H, BAND, BAR, FPS = 1440, 810, 150, 56, 25  # BAND 은 아래 검은 띠(이름 한 줄, 결과 한 줄), BAR 는 위의 통신 상태 띠
LEAD, HOLD, AFTER = 25, 38, 40  # 첫 장면을 멈춰 두는 장 수, 마지막 장면을 멈춰 두는 장 수, 집은 뒤 더 보여 줄 스텝 수
INK, WHITE, BLACK, KEY, SOFT = (17, 17, 17), (255, 255, 255), (11, 11, 11), (36, 88, 242), (143, 143, 143)
STYLE = {"white": (WHITE, INK), "black": (BLACK, WHITE), "blue": (KEY, WHITE)}

CLIPS = {
    # crop 은 원본 장면(1280x720)에서 잘라 낼 가로 구간의 시작. 로봇과 받침, 집는 자리, 부품이 흘러가는 길이 들어오게
    # 눈으로 맞춘 값이다. 세로는 다 쓰고, 칸의 그림 자리에 맞게 줄인다.
    "2장_지연_비교": dict(poster="clip_delay_poster.png", bar=False, crop=307, panels=[
        dict(dir=S["d0"], label="지연 없음", key=False),
        dict(dir=S["unk"], label="통신 지연 " + S["delay"], key=False),
    ]),
    "7장_끊김_비교": dict(poster="clip_blackout_poster.png", bar=True, crop=290, panels=[
        dict(dir=S["brake"], label="그 자리에 멈춤", key=False),
        dict(dir=S["local"], label="예보 없이 전환", key=False),
        dict(dir=S["fore"], label="예보 받고 전환", key=True),
    ]),
}


def font(size):
    f, i = subprocess.run(["fc-match", "-f", "%{file}|%{index}", "Noto Sans CJK KR:bold"], capture_output=True, text=True,
                          check=True).stdout.split("|")
    return ImageFont.truetype(f, size, index=int(i))


F_BAR, F_STATE, F_RESULT, F_LABEL, F_SPEED, F_GOAL = font(34), font(32), font(42), font(40), font(24), font(24)


def text_at(d, x, y, h, text, f, fill, anchor="l"):
    """높이 h 인 줄의 가운데에 글을 놓는다. anchor 는 x 가 왼쪽(l)인지 가운데(m)인지."""
    d.text((x, y + h / 2), text, font=f, fill=fill, anchor=anchor + "m")


def chip(d, x, y, text, style, f, right=False, center=False, outline=INK):
    bg, fg = style if isinstance(style, tuple) else STYLE[style]
    w = d.textlength(text, font=f)
    px, h = round(f.size * 0.5), round(f.size * 1.55)
    if right:
        x -= w + 2 * px
    if center:
        x -= (w + 2 * px) / 2
    d.rectangle([x, y, x + w + 2 * px, y + h], fill=bg, outline=outline, width=2)
    text_at(d, x + px, y, h, text, f, fg)


def goal_label(d, gx, gy, f, dx=40, dy=-64):
    """목표 위치(화면의 초록 공) 옆에 붙이는 딱지. 공에서 딱지까지 선을 긋는다. (gx, gy) 는 화면에서의 공의 자리."""
    h = round(f.size * 1.55)
    d.line([gx + 7, gy - 7, gx + dx, gy + dy + h], fill=WHITE, width=3)
    chip(d, gx + dx, gy + dy, "목표 위치", "white", f)


def state_chip(r, step):
    """끊김 조건에서 그 순간 로봇이 무엇을 하고 있는지. 시점은 모두 result.json 의 값이다."""
    if r["mode"] != "blackout":
        return None
    kind, onset, m = r["arm"].split(":")[0], r["onset"], r["marks"]
    first_local = m.get("내장 AI 의 첫 동작")
    if step <= onset:
        return ("예보 받음, 내장 AI 대기", "blue") if "예보 수신" in m else None
    if step <= onset + r["blackout_steps"]:
        if kind == "brake":
            return ("멈춰서 기다림", "white")
        if kind == "ride":
            return ("받아 둔 동작으로 버팀", "white")
        return ("내장 AI로 작업", "blue" if "예보 수신" in m else "white") if first_local is not None and step >= first_local \
            else ("내장 AI 깨우는 중", "white")
    return ("작업 재개", "white") if kind == "brake" else None


def result_chip(r, step, key):
    """아래 띠에 놓는 결과 딱지 (글, (바탕, 글자), 테두리). 집음은 흰 바탕으로 채우고 놓침은 테두리만 둔다."""
    if r["success"] and step >= r["t_succ"]:
        return ("집음", (WHITE, KEY if key else INK), WHITE)
    if not r["success"] and r["ended_step"] is not None and step >= r["ended_step"] - 1:
        return ("놓침", (BLACK, WHITE), WHITE)
    return None


def build(name, spec, stride, speed_tag):
    panels = spec["panels"]
    n = len(panels)
    pw = W // n
    res = []
    for p in panels:
        with open(os.path.join(V, p["dir"], "result.json"), encoding="utf-8") as f:
            r = json.load(f)
        assert r["every"] == 1 and r["base"] == "mobile", p["dir"]
        res.append(r)
    assert len({(r["seed"], r["policy"]) for r in res}) == 1, "칸마다 시드나 정책이 다르다"
    if spec["bar"]:  # 세 로봇이 같은 끊김을 겪는지 확인한다
        assert len({(r["onset"], r["blackout_steps"], r["seed"]) for r in res}) == 1, "끊김 조건이 서로 다르다"
    t_end = max(r["t_succ"] + AFTER if r["success"] else r["ended_step"] for r in res)
    steps = [0] * LEAD + list(range(0, t_end + 1, stride)) + [t_end] * HOLD
    tmp = tempfile.mkdtemp(prefix="clip_")
    cache = {}
    top = BAR if spec["bar"] else 0
    ih = H - BAND - top                 # 칸에서 그림이 차지하는 높이
    cw = round(pw * 720 / ih)           # 그 높이에 원본의 세로를 다 넣으려면 잘라 낼 가로 폭
    assert spec["crop"] + cw <= 1280, (spec["crop"], cw)

    def frame(i, step):
        r = res[i]
        k = min(step // r["every"], r["frames"] - 1)  # 에피소드가 끝난 뒤에는 마지막 장면에 멈춘다
        if (i, k) not in cache:
            im = Image.open(os.path.join(V, panels[i]["dir"], "frames", f"f{k:04d}.{r.get('fmt', 'png')}")).convert("RGB")
            assert im.size == (1280, 720), im.size
            cache.clear() if len(cache) > 12 else None
            cache[(i, k)] = im.crop((spec["crop"], 0, spec["crop"] + cw, 720)).resize((pw, ih), Image.LANCZOS)
        return cache[(i, k)]

    for j, step in enumerate(steps):
        img = Image.new("RGB", (W, H), BLACK)
        d = ImageDraw.Draw(img)
        for i, p in enumerate(panels):
            x = i * pw
            img.paste(frame(i, step), (x, top))
            g = res[i].get("goal_px", {}).get(res[i]["cams"][0]) if S["goal"] else None
            if g:  # 원본 장면의 화소 좌표를 칸 안의 자리로 옮긴다
                gx, gy = x + (g[0] - spec["crop"]) * ih / 720, top + g[1] * ih / 720
                if x + 10 < gx < x + pw - 170:
                    goal_label(d, gx, gy, F_GOAL)
            st = state_chip(res[i], step)
            if st:
                chip(d, x + 18, top + 18, st[0], st[1], F_STATE)
            d.rectangle([x, H - BAND, x + pw, H], fill=KEY if p["key"] else BLACK)
            text_at(d, x + pw / 2, H - BAND + 8, 64, p["label"], F_LABEL, WHITE, anchor="m")
            rc = result_chip(res[i], step, p["key"])
            if rc:
                chip(d, x + pw / 2, H - 14 - round(F_RESULT.size * 1.55), rc[0], rc[1], F_RESULT, center=True, outline=rc[2])
            if i:
                d.rectangle([x - 1, 0, x + 1, H], fill=WHITE)
        if spec["bar"]:  # 세 칸에 걸친 통신 상태 띠
            r = res[0]
            down = r["onset"] < step <= r["onset"] + r["blackout_steps"]
            if down:
                msg = f"통신 끊김 {(step - r['onset']) * r['step_dt']:.1f}초"
            else:
                msg = "통신 연결" if step <= r["onset"] else "통신 복구"
            d.rectangle([0, 0, W, BAR], fill=BLACK if down else WHITE)
            d.rectangle([0, BAR - 2, W, BAR], fill=INK)
            text_at(d, W / 2, 0, BAR - 2, msg, F_BAR, WHITE if down else INK, anchor="m")
        if speed_tag and spec["bar"]:    # 상태 띠의 오른쪽 끝에 적는다(칸 위쪽의 상태 딱지와 겹치지 않게)
            d.text((W - 20, (BAR - 2) / 2), speed_tag, font=F_SPEED, fill=SOFT, anchor="rm")
        elif speed_tag:
            chip(d, W - 18, 18, speed_tag, "white", F_SPEED, right=True)
        img.save(os.path.join(tmp, f"f{j:04d}.png"))
    os.makedirs(OUT, exist_ok=True)
    mp4 = os.path.join(OUT, name + ".mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", mp4], check=True)
    last = os.path.join(tmp, f"f{len(steps) - 1:04d}.png")
    print(f"{mp4}: {len(steps)}장, {len(steps) / FPS:.1f}초, 끝 스텝 {t_end}, "
          + ", ".join(f"{p['label']}={'집음 ' + str(r['t_succ']) if r['success'] else '놓침 ' + str(r['ended_step'])}"
                      for p, r in zip(panels, res)), flush=True)
    return tmp, last


if __name__ == "__main__":
    for name, spec in CLIPS.items():
        tmp, last = build(name, spec, 1, "0.5배속")
        if S["poster"]:  # 마지막 장면(결과가 다 나온 순간)을 발표 자료의 영상 자리에 놓는 정지 화면으로 쓴다
            os.makedirs(POSTER, exist_ok=True)
            shutil.copy(last, os.path.join(POSTER, spec["poster"]))
        shutil.rmtree(tmp)
        tmp, _ = build(name + "_실제속도", spec, 2, None)
        shutil.rmtree(tmp)
