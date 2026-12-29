"""종합 시연 영상 한 편(약 1분 15초, 자막만으로 읽히게)을 만든다.

찍어 둔 장면(render_conveyor.py 의 결과 폴더)과 글 카드를 이어 붙인다. Isaac 은 쓰지 않고 PIL, Chrome(카드 그리기), ffmpeg 만 쓴다.
흐름은 발표와 같다: 문제(지연 0.04초에 놓침) -> 아이디어(통신 예보) -> 통신(누가 예보하나) -> 실험(지연 값을 알려 주면, 2초 끊김의 세 로봇)
-> 사업 -> 맺음. 숫자는 results/README.md 와 발표 자료의 것을 그대로 옮겼고 새로 만들지 않았다.
"집음"과 "놓침"이 뜨는 시점은 result.json 의 값이다(make_demo_clips.py 와 같은 규칙).

실행:
  ~/isaaclab_ws/venv/bin/python make_demo_film.py                 # 본선/영상/시연_종합.mp4
  ~/isaaclab_ws/venv/bin/python make_demo_film.py --scenes idea net --out /tmp/x.mp4 --sheet /tmp/sheet   # 일부만, 확인용 장면 저장
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

import make_demo_clips as mc

ROOT = os.path.dirname(os.path.abspath(__file__))
S, V = mc.S, mc.V  # 장면 묶음(폴더, 낱말, 숫자)은 make_demo_clips.py 의 SETS 에 있다. 환경 변수 DEMO_SET 으로 고른다
W, H, FPS = 1920, 1080, 25
TOP, BAND, BAR = 120, 170, 60   # 위의 흰 띠(제목), 아래의 검은 띠(이름과 결과), 통신 상태 띠
XF = 8                          # 장면 사이를 겹쳐 넘기는 장 수
INK, WHITE, BLACK, KEY, SOFT, PALE = (17, 17, 17), (255, 255, 255), (11, 11, 11), (36, 88, 242), (143, 143, 143), (189, 189, 189)
TMP = tempfile.mkdtemp(prefix="film_")
_fonts = {}


def F(size, weight="bold"):
    if (size, weight) not in _fonts:
        f, i = subprocess.run(["fc-match", "-f", "%{file}|%{index}", f"Noto Sans CJK KR:{weight}"], capture_output=True, text=True,
                              check=True).stdout.split("|")
        _fonts[(size, weight)] = ImageFont.truetype(f, size, index=int(i))
    return _fonts[(size, weight)]


# ---------------------------------------------------------------- 찍어 둔 장면
class Shot:
    def __init__(self, folder, cam=None):
        self.dir = os.path.join(V, folder)
        with open(os.path.join(self.dir, "result.json"), encoding="utf-8") as f:
            self.r = json.load(f)
        assert self.r["every"] == 1 or self.r["stills"], folder
        self.sub = "frames" if cam is None or cam == self.r["cams"][0] else f"frames_{cam}"
        self.goal = self.r.get("goal_px", {}).get(cam or self.r["cams"][0]) if S["goal"] else None  # 원본 장면에서의 목표 지점
        assert os.path.isdir(os.path.join(self.dir, self.sub)), (folder, cam)
        self.fmt = self.r.get("fmt", "png")
        self.cache = {}

    def raw(self, k):
        return Image.open(os.path.join(self.dir, self.sub, f"f{k:04d}.{self.fmt}")).convert("RGB")

    def index(self, step):  # 에피소드가 끝난 뒤에는 마지막 장면에 멈춘다
        return min(step // self.r["every"], self.r["frames"] - 1)

    def panel(self, step, x0, pw, ih):
        """세로는 다 쓰고 가로는 x0(원본 폭에 대한 비율)부터 칸에 맞는 만큼 잘라 (pw, ih) 로 맞춘다."""
        k = (self.index(step), x0, pw, ih)
        if k not in self.cache:
            if len(self.cache) > 16:
                self.cache.clear()
            im = self.raw(k[0])
            cw = round(pw * im.height / ih)
            a = round(x0 * im.width)
            assert a + cw <= im.width, (a, cw, im.width)
            self.cache[k] = im.crop((a, 0, a + cw, im.height)).resize((pw, ih), Image.LANCZOS)
        return self.cache[k]

    def wide(self, step, y0, ih):
        """화면 폭에 맞춘 뒤 세로로 y0(비율)부터 ih 만큼 자른다."""
        k = (self.index(step), "w", y0, ih)
        if k not in self.cache:
            if len(self.cache) > 16:
                self.cache.clear()
            im = self.raw(k[0])
            if im.width != W:
                im = im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)
            a = round(y0 * im.height)
            assert a + ih <= im.height, (a, ih, im.height)
            self.cache[k] = im.crop((0, a, W, a + ih))
        return self.cache[k]


# ---------------------------------------------------------------- 그리기 도구
def segs_draw(d, x, y, segs, f, anchor="lm"):
    for text, col in segs:
        d.text((x, y), text, font=f, fill=col, anchor=anchor)
        x += d.textlength(text, font=f)
    return x


def segs_width(d, segs, f):
    return sum(d.textlength(t, font=f) for t, _ in segs)


def shade(img, box, alpha, color=BLACK):
    region = img.crop(box)
    img.paste(Image.blend(region, Image.new("RGB", region.size, color), alpha), box)


def box_chip(d, x, y, text, f, bg, fg, outline=None, anchor="l"):
    """딱지 하나. 돌려주는 값은 폭. anchor 가 m 이면 x 가 가운데, r 이면 오른쪽 끝."""
    px, h = round(f.size * 0.5), round(f.size * 1.55)
    w = round(d.textlength(text, font=f)) + 2 * px
    x = x - w // 2 if anchor == "m" else x - w if anchor == "r" else x
    d.rectangle([x, y, x + w, y + h], fill=bg, outline=outline or bg, width=3)
    d.text((x + px, y + h / 2), text, font=f, fill=fg, anchor="lm")
    return w


def goal_label(d, gx, gy, f, dx=44, dy=-76):
    """목표 위치(화면의 초록 공) 옆에 붙이는 딱지. 공에서 딱지까지 선을 긋는다."""
    h = round(f.size * 1.55)
    d.line([gx + 8, gy - 8, gx + dx, gy + dy + h], fill=WHITE, width=3)
    box_chip(d, gx + dx, gy + dy, "목표 위치", f, WHITE, INK, outline=INK)


def top_band(d, num, segs):
    d.rectangle([0, 0, W, TOP], fill=WHITE)
    d.rectangle([0, TOP - 4, W, TOP], fill=INK)
    cy = (TOP - 4) // 2
    d.ellipse([52, cy - 26, 104, cy + 26], fill=INK)
    d.text((78, cy - 1), str(num), font=F(30), fill=WHITE, anchor="mm")
    segs_draw(d, 126, cy - 2, segs, F(50))


def sim_tag(img, d, lines=("NVIDIA Isaac Lab 시뮬레이션, 0.5배속",)):
    """장면의 오른쪽 아래(검은 띠 바로 위)에 적는 작은 꼬리표. 칸 위쪽의 상태 딱지와 겹치지 않는 자리다."""
    f = F(22, "regular")
    w = max(d.textlength(t, font=f) for t in lines) + 28
    h = 14 + 30 * len(lines)
    y = H - BAND - h - 14
    shade(img, (int(W - w - 16), y, W - 16, y + h), 0.62)
    for i, t in enumerate(lines):
        d.text((W - 30, y + 22 + 30 * i), t, font=f, fill=WHITE, anchor="rm")


def panels_frame(num, segs, panels, step, x0, bar=False, numbers=False):
    """여러 로봇을 나란히 보이는 장면 한 장."""
    img = Image.new("RGB", (W, H), BLACK)
    d = ImageDraw.Draw(img)
    n = len(panels)
    pw = W // n
    top = TOP + (BAR if bar else 0)
    ih = H - BAND - top
    for i, p in enumerate(panels):
        x, r = i * pw, p["shot"].r
        img.paste(p["shot"].panel(step, x0, pw, ih), (x, top))
        if p["shot"].goal:
            sw, sh = p["shot"].raw(0).size
            gx, gy = x + (p["shot"].goal[0] - round(x0 * sw)) * ih / sh, top + p["shot"].goal[1] * ih / sh
            if x + 10 < gx < x + pw - 200:
                goal_label(d, gx, gy, F(28))
        st = mc.state_chip(r, step)
        if st:
            bg, fg = mc.STYLE[st[1]]
            box_chip(d, x + 22, top + 22, st[0], F(34), bg, fg, outline=INK)
        d.rectangle([x, H - BAND, x + pw, H], fill=KEY if p.get("key") else BLACK)
        d.text((x + pw / 2, H - BAND + 44), p["label"], font=F(44), fill=WHITE, anchor="mm")
        rc = mc.result_chip(r, step, p.get("key"))
        if rc:
            f_c, f_n, f_s = F(40), F(60), F(30, "regular")
            cw = round(d.textlength(rc[0], font=f_c)) + 40
            if numbers:
                total = cw + 28 + d.textlength("성공률 ", font=f_s) + d.textlength(p["num"], font=f_n)
                cx = x + (pw - total) / 2
                box_chip(d, cx, H - 92, rc[0], f_c, rc[1][0], rc[1][1], outline=rc[2])
                cx += cw + 28
                d.text((cx, H - 58), "성공률 ", font=f_s, fill=WHITE, anchor="lm")
                d.text((cx + d.textlength("성공률 ", font=f_s), H - 62), p["num"], font=f_n, fill=WHITE, anchor="lm")
            else:
                box_chip(d, x + pw / 2, H - 92, rc[0], f_c, rc[1][0], rc[1][1], outline=rc[2], anchor="m")
        if i:
            d.rectangle([x - 2, top, x + 1, H], fill=WHITE)
    if bar:
        r = panels[0]["shot"].r
        down = r["onset"] < step <= r["onset"] + r["blackout_steps"]
        msg = f"통신 끊김 {(step - r['onset']) * r['step_dt']:.1f}초" if down else ("통신 연결" if step <= r["onset"] else "통신 복구")
        d.rectangle([0, TOP, W, TOP + BAR], fill=BLACK if down else WHITE)
        d.rectangle([0, TOP + BAR - 3, W, TOP + BAR], fill=INK)
        d.text((W / 2, TOP + (BAR - 3) / 2), msg, font=F(36), fill=WHITE if down else INK, anchor="mm")
    top_band(d, num, segs)
    sim_tag(img, d, ("NVIDIA Isaac Lab 시뮬레이션, 0.5배속", "성공률은 조건별 3,072회의 결과") if numbers
            else ("NVIDIA Isaac Lab 시뮬레이션, 0.5배속",))
    return img


def full_frame(num, segs, shot, step, y0, caption, sub=None, result=False):
    """한 로봇을 화면 가득 보이는 장면 한 장."""
    img = Image.new("RGB", (W, H), BLACK)
    d = ImageDraw.Draw(img)
    img.paste(shot.wide(step, y0, H - TOP - BAND), (0, TOP))
    if shot.goal:
        sw, sh = shot.raw(0).size
        k = W / sw
        goal_label(d, shot.goal[0] * k, TOP + shot.goal[1] * k - round(y0 * sh * k), F(30))
    d.text((64, H - BAND + (58 if sub else 85)), caption, font=F(46), fill=WHITE, anchor="lm")
    if sub:
        d.text((64, H - BAND + 122), sub, font=F(32, "regular"), fill=PALE, anchor="lm")
    if result:
        rc = mc.result_chip(shot.r, step, False)
        if rc:
            box_chip(d, W - 64, H - BAND + 48, rc[0], F(48), rc[1][0], rc[1][1], outline=rc[2], anchor="r")
    top_band(d, num, segs)
    sim_tag(img, d)
    return img


def title_frame(shot):
    img = Image.blend(shot.wide(0, 0.0, H), Image.new("RGB", (W, H), BLACK), 0.68)
    d = ImageDraw.Draw(img)
    d.text((120, 170), "2026 차세대통신 x 융합 창업 아이디어 경진대회 본선", font=F(32), fill=WHITE, anchor="lm")
    d.text((116, 420), "통신이 흔들려도,", font=F(112, "black"), fill=WHITE, anchor="lm")
    d.text((116, 566), "로봇은 멈추지 않는다", font=F(112, "black"), fill=WHITE, anchor="lm")
    d.rectangle([120, 690, 1180, 693], fill=WHITE)
    x = segs_draw(d, 120, 770, [("로보캐스트", WHITE)], F(56))
    x = segs_draw(d, x + 30, 770, [("RoboCast", PALE)], F(56, "regular"))
    x += 40 + box_chip(d, x + 40, 770 - 34, "통신 예보 서비스", F(42), KEY, WHITE)
    box_chip(d, x + 20, 770 - 34, "시연 영상", F(42), BLACK, WHITE, outline=WHITE)
    d.text((120, 900), "팀 도플러 DOPPLER", font=F(32, "regular"), fill=PALE, anchor="lm")
    d.text((120 + d.textlength("팀 도플러 DOPPLER", font=F(32, "regular")) + 36, 900), "김광빈, 강재구, 오병익, 권도담", font=F(32), fill=WHITE,
           anchor="lm")
    return img


def closing_frame(shot, k):
    im = shot.raw(k)
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    img = Image.blend(im, Image.new("RGB", (W, H), BLACK), 0.74)
    d = ImageDraw.Draw(img)
    d.text((116, 330), "통신이 흔들려도 작업은 멈추지 않도록,", font=F(88, "black"), fill=WHITE, anchor="lm")
    x = segs_draw(d, 116, 450, [("네트워크와 로봇을 ", WHITE), ("예보로 잇겠습니다", (106, 148, 255))], F(88, "black"))
    d.rectangle([120, 560, 1180, 563], fill=WHITE)
    x = segs_draw(d, 120, 630, [("로보캐스트", WHITE)], F(48))
    x = segs_draw(d, x + 26, 630, [("RoboCast", PALE)], F(48, "regular"))
    d.text((x + 60, 630), "팀 도플러 DOPPLER", font=F(36, "regular"), fill=PALE, anchor="lm")
    notes = ["자체 시뮬레이션입니다(NVIDIA Isaac Lab, 조건별 3,072회). 영상은 시드 하나의 예시이고 성공률은 반복 실험의 결과입니다.",
             f"{S['item']}, 이동 받침, {S['scene']}은 겉모습입니다(충돌 형상은 상자, 주행은 모사하지 않음, 줄지어 흐르는 다른 {S['part']}은 배경).",
             "예보는 1초 앞에서 끊김의 90%를 알아챈다고 가정했습니다(인용한 연구의 수준). 가격과 시장 규모는 가설입니다."]
    for i, t in enumerate(notes):
        d.text((120, 868 + 48 * i), t, font=F(28, "regular"), fill=PALE, anchor="lm")
    return img


# ---------------------------------------------------------------- 글 카드 (SVG 를 Chrome 으로 그린다)
ICON = {
    "sun": '<path d="M8 12a4 4 0 1 0 8 0a4 4 0 1 0 -8 0"/><path d="M3 12h1m8 -9v1m8 8h1m-9 8v1m-6.4 -15.4l.7 .7m12.1 -.7l-.7 .7m0 11.4l.7 .7m-12.1 -.7l-.7 .7"/>',
    "cloud": '<path d="M6.657 18c-2.572 0 -4.657 -2.007 -4.657 -4.483c0 -2.475 2.085 -4.482 4.657 -4.482c.393 -1.762 1.794 -3.2 3.675 -3.773c1.88 -.572 3.956 -.193 5.444 1c1.488 1.19 2.162 3.007 1.77 4.769h.99c1.913 0 3.464 1.56 3.464 3.486c0 1.927 -1.551 3.487 -3.465 3.487h-11.878"/>',
    "storm": '<path d="M7 18a4.6 4.4 0 0 1 0 -9a5 4.5 0 0 1 11 2h1a3.5 3.5 0 0 1 0 7h-1"/><path d="M13 14l-2 4l3 0l-2 4"/>',
    "tower": '<path d="M11 12a1 1 0 1 0 2 0a1 1 0 1 0 -2 0"/><path d="M16.616 13.924a5 5 0 1 0 -9.23 0"/><path d="M20.307 15.469a9 9 0 1 0 -16.615 0"/><path d="M9 21l3 -9l3 9"/><path d="M10 19h4"/>',
    "ric": '<path d="M11 12a1 1 0 1 0 2 0a1 1 0 1 0 -2 0"/><path d="M15.51 15.56a5 5 0 1 0 -3.51 1.44"/><path d="M18.832 17.86a9 9 0 1 0 -6.832 3.14"/><path d="M12 12v9"/>',
    "server": '<path d="M3 7a3 3 0 0 1 3 -3h12a3 3 0 0 1 3 3v2a3 3 0 0 1 -3 3h-12a3 3 0 0 1 -3 -3v-2"/><path d="M3 15a3 3 0 0 1 3 -3h12a3 3 0 0 1 3 3v2a3 3 0 0 1 -3 3h-12a3 3 0 0 1 -3 -3l0 -2"/><path d="M7 8l0 .01"/><path d="M7 16l0 .01"/><path d="M11 8h6"/><path d="M11 16h6"/>',
    "robot": '<path d="M6 6a2 2 0 0 1 2 -2h8a2 2 0 0 1 2 2v4a2 2 0 0 1 -2 2h-8a2 2 0 0 1 -2 -2l0 -4"/><path d="M12 2v2"/><path d="M9 12v9"/><path d="M15 12v9"/><path d="M5 16l4 -2"/><path d="M15 14l4 2"/><path d="M9 18h6"/><path d="M10 8v.01"/><path d="M14 8v.01"/>',
}


def icon(name, x, y, scale, stroke):
    return (f'<g transform="translate({x},{y}) scale({scale})" fill="none" stroke="{stroke}" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round">{ICON[name]}</g>')


def T(x, y, text, size, weight=700, fill="#111111", anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{text}</text>'


def head(num, label, title):
    return (f'<circle cx="122" cy="98" r="26" fill="#111111"/>' + T(122, 109, num, 30, 700, "#FFFFFF", "middle")
            + T(166, 109, label, 32, 500, "#5C5C5C") + title + '<rect x="96" y="262" width="1728" height="5" fill="#111111"/>')


def render_card(name, body):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="\'Noto Sans CJK KR\', sans-serif"><rect width="{W}" height="{H}" fill="#FFFFFF"/>{body}</svg>')
    path, png = os.path.join(TMP, name + ".svg"), os.path.join(TMP, name + ".png")
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}",
                    f"--screenshot={png}", "file://" + path], check=True, capture_output=True)
    im = Image.open(png).convert("RGB")
    assert im.size == (W, H), im.size
    return im


def card_scene(name, stages):
    """stages 는 (초, 그때까지 쌓인 SVG 본문)의 목록. 요소가 하나씩 나타난다."""
    prev = None
    for i, (sec, body) in enumerate(stages):
        im = render_card(f"{name}_{i}", body)
        n = round(sec * FPS)
        for j in range(n):
            yield Image.blend(prev, im, (j + 1) / 6) if prev is not None and j < 5 else im
        prev = im


def bars(x, y, on, c_on, c_off):
    out = ""
    for i in range(4):
        h = 18 + 13 * i
        out += f'<rect x="{x + 22 * i}" y="{y - h}" width="13" height="{h}" fill="{c_on if i < on else c_off}"/>'
    return out


def idea_stages():
    hd = head(2, "아이디어", T(96, 218, "날씨처럼, 통신도 예보할 수 있다면", 78, 900))
    y, w, h = 306, 552, 392
    c1 = (f'<rect x="96" y="{y}" width="{w}" height="{h}" rx="10" fill="#E9F0FF"/>' + icon("sun", 132, y + 34, 3.4, "#111111")
          + bars(516, y + 112, 4, "#2458F2", "#2458F2") + T(132, y + 216, "맑음", 64) + T(132, y + 268, "예보: 지연이 작다", 30, 500, "#1A3FB0")
          + T(132, y + 334, "최고 속도로 작업합니다", 38, 500))
    c2 = (f'<rect x="684" y="{y}" width="{w}" height="{h}" rx="10" fill="#F1F1F1"/>' + icon("cloud", 720, y + 34, 3.4, "#5C5C5C")
          + bars(1104, y + 112, 2, "#5C5C5C", "#DADADA") + T(720, y + 216, "흐림", 64) + T(720, y + 268, "예보: 곧 지연이 커진다", 30, 500, "#5C5C5C")
          + T(720, y + 322, "동작을 미리 더 받아 두고", 36, 500) + T(720, y + 366, "속도를 낮춥니다", 36, 500))
    c3 = (f'<rect x="1272" y="{y}" width="{w}" height="{h}" rx="10" fill="#111111"/>' + icon("storm", 1308, y + 34, 3.4, "#FFFFFF")
          + bars(1692, y + 112, 1, "#FFFFFF", "#5C5C5C") + T(1308, y + 216, "폭풍", 64, 700, "#FFFFFF")
          + T(1308, y + 268, "예보: 곧 끊긴다", 30, 500, "#BDBDBD") + T(1308, y + 322, "꺼 둔 내장 AI를 미리 깨워", 36, 500, "#FFFFFF")
          + T(1308, y + 366, "작업을 이어 갑니다", 36, 500, "#FFFFFF"))
    prod = ('<rect x="96" y="740" width="840" height="3" fill="#111111"/><rect x="984" y="740" width="840" height="3" fill="#111111"/>'
            + T(96, 786, "네트워크 쪽", 26, 500, "#5C5C5C") + T(96, 844, "예보 API", 50) + T(96, 896, "“몇 초 뒤, 얼마나, 얼마 동안”을 네트워크가 알려 줍니다", 30, 400)
            + T(984, 786, "로봇 쪽", 26, 500, "#5C5C5C") + T(984, 844, "적응 제어 SDK", 50) + T(984, 896, S.get("idea_sdk", "로봇과 엣지 AI가 예보에 맞춰 동작을 바꿉니다"), 30, 400)
            + f'<text x="96" y="1004" font-size="42" font-weight="500" fill="#111111">비가 올 줄 알면 우산을 챙기듯, '
              f'<tspan font-weight="700" fill="#2458F2">통신이 나빠질 줄 알면 로봇은 대비합니다.</tspan></text>')
    return [(1.0, hd), (1.1, hd + c1), (1.3, hd + c1 + c2), (1.8, hd + c1 + c2 + c3), (3.8, hd + c1 + c2 + c3 + prod)]


def net_stages():
    hd = head(3, "차세대통신 활용", T(96, 218, "다가올 지연은 네트워크가 가장 먼저 압니다", 78, 900))
    arrow = ('<defs><marker id="a" markerWidth="12" markerHeight="12" refX="9" refY="6" orient="auto"><path d="M1 1L10 6L1 11" fill="none" '
             'stroke="#111111" stroke-width="2.5"/></marker></defs>')
    bs = (icon("tower", 96, 318, 4.2, "#111111") + T(96, 486, "기지국", 60) + T(96, 538, "단말마다 무선 지표를 냅니다", 30, 500, "#5C5C5C")
          + T(96, 584, "신호 품질의 추세, 재전송,", 28, 400, "#5C5C5C") + T(96, 624, "대기열, 핸드오버 결정", 28, 400, "#5C5C5C"))
    ric = (arrow + '<line x1="556" y1="470" x2="668" y2="470" stroke="#111111" stroke-width="3" marker-end="url(#a)"/>'
           + '<rect x="692" y="306" width="520" height="350" rx="10" fill="#2458F2"/>' + icon("ric", 730, 334, 3.4, "#FFFFFF")
           + T(730, 480, "지능형 제어기", 56, 700, "#FFFFFF") + T(730, 520, "near-RT RIC, 개방형 기지국 구조", 24, 400, "#DCE6FF")
           + T(730, 582, "0.01~1초 주기로", 38, 700, "#FFFFFF") + T(730, 630, "지연과 끊김을 예측", 38, 700, "#FFFFFF"))
    way = ('<line x1="1226" y1="440" x2="1300" y2="392" stroke="#111111" stroke-width="3" marker-end="url(#a)"/>'
           '<line x1="1226" y1="520" x2="1300" y2="568" stroke="#111111" stroke-width="3" marker-end="url(#a)"/>'
           + '<rect x="1324" y="310" width="104" height="38" fill="#111111"/>' + T(1376, 338, "경로 A", 24, 700, "#FFFFFF", "middle")
           + icon("server", 1324, 362, 2.4, "#111111") + T(1398, 406, "엣지 AI 서버", 44) + T(1324, 458, "무선 구간을 거치지 않고 닿습니다", 26, 400, "#5C5C5C")
           + '<rect x="1324" y="498" width="104" height="38" fill="#111111"/>' + T(1376, 526, "경로 B", 24, 700, "#FFFFFF", "middle")
           + icon("robot", 1324, 550, 2.4, "#111111") + T(1398, 594, "로봇", 44) + T(1324, 646, "내장 AI를 미리 깨우게 합니다", 26, 400, "#5C5C5C"))
    ev = ('<rect x="96" y="706" width="1728" height="3" fill="#111111"/>' + T(96, 752, "예보가 가능하다는 근거", 26, 500, "#5C5C5C")
          + T(96, 818, "0.1초 앞", 46, 700, "#2458F2") + T(340, 816, "지연 초과를 정밀도 0.90, 재현율 0.89로 예측", 38, 500)
          + T(1824, 816, "5G 밀리미터파 실내 시험망, Rao 외 2022", 24, 400, "#5C5C5C", "end")
          + '<rect x="96" y="842" width="1728" height="1" fill="#DADADA"/>'
          + T(96, 896, "1초 앞", 46, 700, "#2458F2") + T(340, 894, "끊김을 정확도 90% 이상으로 예측", 38, 500)
          + T(1824, 894, "밀리미터파, 레이더 센서, Demirhan과 Alkhateeb 2021", 24, 400, "#5C5C5C", "end")
          + '<rect x="96" y="930" width="1728" height="96" fill="#F1F1F1"/>'
          + f'<text x="124" y="990" font-size="30" font-weight="700" fill="#111111">두 근거 모두 밀리미터파 조건입니다. '
            f'<tspan font-weight="400">국내 특화망의 두 대역(4.7GHz, 28GHz)에서의 정확도는 저희가 실측할 과제입니다.</tspan></text>')
    return [(1.0, hd), (1.2, hd + bs), (1.8, hd + bs + ric), (1.8, hd + bs + ric + way), (3.6, hd + bs + ric + way + ev)]


def biz_stages():
    hd = head(5, "사업화 및 확장", T(96, 218, "통신사를 기다리지 않고, 진단에서 시작합니다", 78, 900))

    def step(x, y, n, small, name, lines, fill, fg, sub):
        out = f'<rect x="{x}" y="{y}" width="552" height="{724 - y}" fill="{fill}"/>' + T(x + 36, y + 104, n, 104, 900, fg)
        out += T(x + 120, y + 96, small, 28, 500, sub) + T(x + 36, y + 176, name, 52, 700, fg)
        for i, t in enumerate(lines):
            out += T(x + 36, y + 232 + 42 * i, t, 29, 400, sub)
        return out

    s1 = step(96, 386, 1, "도입 전, 통신사 없이", "지연 내성 진단", ["고객의 로봇 AI가 지연에 얼마나 약한지", "시뮬레이션으로 잽니다.", "통신사 연동 전의 첫 상품"],
              "#2458F2", "#FFFFFF", "#DCE6FF")
    s2 = step(684, 346, 2, "로봇 1대당", "월 7만 원 구독", ["로봇 구독료의 2~3%.", "통신 탓의 실패와 사람의 개입이", "그만큼 줄면 본전"], "#F1F1F1", "#111111", "#5C5C5C")
    s3 = step(1272, 306, 3, "통신사와 함께", "예보 API 수익 배분", ["로봇 전용 요금제의 부가 상품"], "#E3E3E3", "#111111", "#5C5C5C")
    mk = ('<rect x="96" y="760" width="1728" height="3" fill="#111111"/>' + T(96, 806, "첫 시장", 26, 500, "#5C5C5C")
          + T(96, 880, "국내 5G 특화망 104개소", 62) + T(96, 934, "돈을 내는 쪽은 로봇 제조사와 SI 기업, 예보를 여는 쪽은 특화망 사업자와 통신사", 30, 400, "#5C5C5C")
          + T(1824, 846, S.get("biz_sam", "유효 시장 연 15억 원"), 48, 700, "#111111", "end")
          + T(1824, 894, S.get("biz_grow", "확장하면 358억 원"), 30, 500, "#5C5C5C", "end")
          + T(96, 1010, "가격과 시장 규모는 가설입니다. 고객 면담으로 확인합니다.", 26, 400, "#8F8F8F"))
    return [(0.9, hd), (1.3, hd + s1), (1.3, hd + s1 + s2), (1.3, hd + s1 + s2 + s3), (3.2, hd + s1 + s2 + s3 + mk)]


# ---------------------------------------------------------------- 장면
def run_steps(lead, t_end, hold, start=0):
    """(스텝, 단계)의 목록: 첫 장면 멈춤, 본편(스텝마다 한 장 = 0.5배속), 마지막 장면 멈춤."""
    return [(start, "lead")] * round(lead * FPS) + [(s, "run") for s in range(start, t_end + 1)] + [(t_end, "hold")] * round(hold * FPS)


def end_step(shots, after=40):
    return max(s.r["t_succ"] + after if s.r["success"] else s.r["ended_step"] for s in shots)


def scene_open():
    """표지(멈춘 장면 위의 제목) 뒤에 라인 전체, 이어서 손 쪽을 크게."""
    wide, hero = Shot(S["hd0"], "fwide"), Shot(S["hd0"], "fhero")
    t = title_frame(wide)
    for _ in range(round(3.0 * FPS)):
        yield t
    seg = [(S["open_title"], INK)] if S.get("open_title") else [("요즘 로봇은 ", INK), ("두뇌(AI)를 몸 밖에", INK), (" 둡니다", INK)]
    for step, _ in run_steps(0.6, end_step([wide], 30), 0.4):
        yield full_frame(1, seg, wide, step, Y_WIDE, S.get("open_caption", f"이동형 로봇팔이 컨베이어 위로 흘러오는 {S['item']}를 집습니다."),
                         S.get("open_sub", "두뇌는 엣지 서버에 있고, 동작 명령은 무선으로 내려옵니다."))
    for step, _ in run_steps(0.3, end_step([hero], 40), 1.3):
        yield full_frame(1, seg, hero, step, Y_HERO, f"통신 지연이 없으면, 로봇은 {S['item']}{S.get('obj_josa', '를')} 놓치지 않습니다.",
                         f"지연이 없을 때의 성공률 {S['n_d0']}", result=True)


def scene_delay():
    miss = Shot(S["hd_unk"], "fhero")
    seg = [("그런데 통신이 ", INK), (S["delay"], INK), (" 늦어지면", INK)]
    for step, _ in run_steps(0.6, miss.r["ended_step"], 1.5):
        yield full_frame(1, seg, miss, step, Y_HERO, f"같은 로봇, 같은 {S['part']}입니다. 통신만 {S['delay']} 늦었습니다.", result=True)
    a, b = Shot(S["d0"]), Shot(S["unk"])
    panels = [dict(shot=a, label="지연 없음", num=S["n_d0"]), dict(shot=b, label="통신 지연 " + S["delay"], num=S["n_unk"])]
    seg = [(f"{S['delay']} 늦었을 뿐인데, 로봇은 {S['part']}을 놓칩니다", INK)]
    for step, ph in run_steps(0.8, end_step([a, b]), 3.0):
        yield panels_frame(1, seg, panels, step, X_TWO, numbers=(ph == "hold"))


def scene_known():
    a, b = Shot(S["unk"]), Shot(S["known"])
    panels = [dict(shot=a, label="지연을 모르는 로봇", num=S["n_unk"]), dict(shot=b, label="지연 값을 받은 로봇", num=S["n_known"], key=True)]
    seg = [(f"같은 {S['delay']} 지연. ", INK), ("지연 값을 알려 주면 다시 집습니다", KEY)]
    for step, ph in run_steps(1.0, end_step([a, b]), 3.0):
        yield panels_frame(4, seg, panels, step, X_TWO, numbers=(ph == "hold"))


def scene_blackout():
    s = [Shot(S["brake"]), Shot(S["local"]), Shot(S["fore"])]
    assert len({(x.r["onset"], x.r["blackout_steps"], x.r["seed"]) for x in s}) == 1, "끊김 조건이 서로 다르다"
    panels = [dict(shot=s[0], label="그 자리에 멈춤", num=S["n_brake"]), dict(shot=s[1], label="예보 없이 전환", num=S["n_local"]),
              dict(shot=s[2], label="예보 받고 전환", num=S["n_fore"], key=True)]
    for step, ph in run_steps(1.8, end_step(s), 3.6):
        seg = [("같은 2초 끊김. ", INK), (S.get("blackout_caption", f"예보를 받은 로봇만 {S['part']}을 집습니다"), KEY)] if ph == "hold" else [("통신이 2초 끊기면", INK)]
        img = panels_frame(4, seg, panels, step, X_THREE, bar=True, numbers=(ph == "hold"))
        if ph == "hold" and S["gain"]:   # 예보 받음과 예보 없음의 차이가 없는 묶음에서는 딱지를 띄우지 않는다
            d = ImageDraw.Draw(img)
            box_chip(d, W - 40, 24, "예보만의 효과 " + S["gain"], F(40), KEY, WHITE, anchor="r")
        yield img


def scene_close():
    c = closing_frame(Shot(S["stills"], "fback"), S["close_frame"])
    for _ in range(round(5.5 * FPS)):
        yield c


SCENES = {"open": scene_open, "delay": scene_delay, "idea": lambda: card_scene("idea", idea_stages()),
          "net": lambda: card_scene("net", net_stages()), "known": scene_known, "blackout": scene_blackout,
          "biz": lambda: card_scene("biz", biz_stages()), "close": scene_close}
# 장면을 자르는 자리(원본에 대한 비율). 눈으로 맞춘 값이다
Y_WIDE, Y_HERO = 0.14, 0.13     # 화면 가득 쓰는 장면에서 세로로 잘라 낼 시작
X_TWO, X_THREE = 0.20, 0.22     # 두 칸, 세 칸에서 가로로 잘라 낼 시작

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=list(SCENES))
    ap.add_argument("--out", default=os.path.join(mc.OUT, "시연_종합.mp4"))
    ap.add_argument("--sheet", default="", help="주면 이 폴더에 1초마다 한 장씩 확인용 장면을 저장한다")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.sheet:
        os.makedirs(a.sheet, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", a.out],
                          stdin=subprocess.PIPE)
    n, last = 0, None
    for name in a.scenes:
        n0 = n
        for j, img in enumerate(SCENES[name]()):
            out = Image.blend(last, img, (j + 1) / (XF + 1)) if last is not None and j < XF else img
            ff.stdin.write(out.tobytes())
            if a.sheet and n % FPS == 0:
                out.resize((960, 540), Image.LANCZOS).save(os.path.join(a.sheet, f"t{n // FPS:03d}_{name}.jpg"), quality=88)
            n += 1
            keep = img
        last = keep
        print(f"{name}: {n0 / FPS:.1f}초부터 {(n - n0) / FPS:.1f}초", flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    shutil.rmtree(TMP)
    print(f"{a.out}: {n}장, {n / FPS:.1f}초", flush=True)
