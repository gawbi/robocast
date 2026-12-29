"""렌더링 프레임을 슬라이드용 필름스트립 한 장으로 합친다.
실행: ~/isaaclab_ws/venv/bin/python make_filmstrip.py
"""
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
SETS = {
    "results/filmstrip_delay0_vs_40ms.png": [("d0_none", "지연 0 ms", "큐브를 목표로 옮김"), ("d2_none", "지연 40 ms", "큐브를 잡지 못함")],
    # 액션 청크 정책, 둘 다 지연 40ms. 시드 0의 첫 에피소드를 그대로 찍은 예시 1건씩이다.
    "results/chunk/filmstrip_chunk_40ms.png": [("chunk_d2_assume_0", "지연을 모름", "큐브를 잡지 못함"),
                                               ("chunk_d2_assume_true", "지연을 앎", "큐브를 목표로 옮김")],
}
steps = [(25, "0.5초"), (50, "1.0초"), (100, "2.0초"), (200, "4.0초")]
crop = (240, 0, 1040, 560)  # 1280x720 에서 로봇·큐브·목표가 들어오는 영역
tw, th = 480, 336
left, top, gap = 250, 64, 8
for out, rows in SETS.items():
    W = left + len(steps) * tw + (len(steps) - 1) * gap + 16
    H = top + len(rows) * th + (len(rows) - 1) * gap + 16
    img = Image.new("RGB", (W, H), "#fcfcfb")
    d = ImageDraw.Draw(img)
    f_head = ImageFont.truetype(FONT, 30, index=1)
    f_row = ImageFont.truetype(BOLD, 36, index=1)
    f_sub = ImageFont.truetype(FONT, 26, index=1)
    for k, (_, label) in enumerate(steps):
        x = left + k * (tw + gap)
        d.text((x + tw / 2, top / 2), label, font=f_head, fill="#52514e", anchor="mm")
    for r, (name, title, sub) in enumerate(rows):
        y = top + r * (th + gap)
        d.text((16, y + th / 2 - 26), title, font=f_row, fill="#0b0b0b", anchor="lm")
        d.text((16, y + th / 2 + 24), sub, font=f_sub, fill="#52514e", anchor="lm")
        for k, (s, _) in enumerate(steps):
            fr = Image.open(f"results/frames/{name}/step{s:03d}.png").crop(crop).resize((tw, th), Image.LANCZOS)
            img.paste(fr, (left + k * (tw + gap), y))
    img.save(out)
    print("saved", out, img.size)

