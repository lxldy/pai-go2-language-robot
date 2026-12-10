"""Text / HUD overlays for the demo video (Japanese capable, via Pillow)."""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\meiryo.ttc",
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\msgothic.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc",
]
_BOLD_CANDIDATES = [r"C:\Windows\Fonts\meiryob.ttc", r"C:\Windows\Fonts\YuGothB.ttc"] + _FONT_CANDIDATES


def _font(size, bold=False):
    for p in _BOLD_CANDIDATES if bold else _FONT_CANDIDATES:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONTS = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in FONTS:
        FONTS[k] = _font(size, bold)
    return FONTS[k]


def fit(draw, text, fnt, max_w):
    """Truncate text with an ellipsis so that it fits into max_w pixels."""
    if draw.textlength(text, font=fnt) <= max_w:
        return text
    while text and draw.textlength(text + "…", font=fnt) > max_w:
        text = text[:-1]
    return text + "…"


def panel(draw, xy, fill=(10, 14, 24, 190)):
    draw.rounded_rectangle(xy, radius=14, fill=fill)


def draw_hud(frame, title, instruction, reasoning, steps, cur_idx, cmd, vel, speed_note="", extra=None, inset=None):
    """frame: HxWx3 uint8. steps: list of str. cmd/vel: (vx, vy, wz)."""
    img = Image.fromarray(frame).convert("RGBA")
    W, H = img.size
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # top banner: instruction
    panel(d, (20, 18, W - 20, 132))
    d.text((40, 26), title, font=font(22, True), fill=(140, 200, 255, 255))
    instr = f"指示: 「{instruction}」"
    size = 30
    while size > 20 and d.textlength(instr, font=font(size, True)) > W - 80:
        size -= 1
    d.text((40, 56 + (30 - size) // 2), instr, font=font(size, True), fill=(255, 255, 255, 255))
    if reasoning:
        d.text((40, 98), fit(d, f"Gemini Robotics-ER: {reasoning}", font(19), W - 90), font=font(19), fill=(200, 220, 200, 255))

    # right: plan
    if steps:
        h = 46 + 30 * len(steps)
        x0 = W - 470
        panel(d, (x0, 150, W - 20, 150 + h))
        d.text((x0 + 18, 158), "LLMプラン → スキル列", font=font(20, True), fill=(255, 220, 120, 255))
        for i, s in enumerate(steps):
            col = (120, 255, 140, 255) if i == cur_idx else ((150, 150, 150, 255) if i < cur_idx else (235, 235, 235, 255))
            mark = "▶" if i == cur_idx else ("✓" if i < cur_idx else "・")
            d.text((x0 + 18, 190 + 30 * i), fit(d, f"{mark} {s}", font(19, i == cur_idx), 430), font=font(19, i == cur_idx), fill=col)

    # bottom-left: command vs measured velocity
    panel(d, (20, H - 118, 560, H - 20))
    d.text((40, H - 110), "RLポリシー入力 (指令)  vs  実測", font=font(19, True), fill=(140, 200, 255, 255))
    d.text((40, H - 80), f"vx {cmd[0]:+.2f} / {vel[0]:+.2f} m/s   vy {cmd[1]:+.2f} / {vel[1]:+.2f} m/s", font=font(20), fill=(255, 255, 255, 255))
    d.text((40, H - 52), f"ωz {cmd[2]:+.2f} / {vel[2]:+.2f} rad/s", font=font(20), fill=(255, 255, 255, 255))
    if extra:
        d.text((300, H - 52), extra, font=font(20, True), fill=(255, 170, 90, 255))
    if speed_note:
        d.text((W - 160, H - 60), speed_note, font=font(30, True), fill=(255, 255, 255, 230))

    out = Image.alpha_composite(img, ov).convert("RGB")
    if inset is not None:
        ins = Image.fromarray(inset).resize((300, 300))
        out.paste(ins, (20, 150))
        ImageDraw.Draw(out).rectangle((20, 150, 320, 450), outline=(255, 255, 255), width=2)
        ImageDraw.Draw(out).text((28, 154), "俯瞰カメラ (VLM入力)", font=font(16, True), fill=(255, 255, 255))
    return np.asarray(out)


def title_card(W, H, lines, sub=None, bg=(12, 18, 32), y0=None):
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    y = H // 2 - 40 * len(lines) if y0 is None else y0
    for i, (txt, size, color) in enumerate(lines):
        f = font(size, True)
        w = d.textlength(txt, font=f)
        d.text(((W - w) / 2, y), txt, font=f, fill=color)
        y += int(size * 1.6)
    if sub:
        f = font(22)
        w = d.textlength(sub, font=f)
        d.text(((W - w) / 2, H - 80), sub, font=f, fill=(170, 170, 170))
    return np.asarray(img)


def caption(frame, text, sub=None, speed_note=""):
    img = Image.fromarray(frame).convert("RGBA")
    W, H = img.size
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    panel(d, (20, 18, W - 20, 100 if sub else 76))
    d.text((40, 28), text, font=font(30, True), fill=(255, 255, 255, 255))
    if sub:
        d.text((40, 66), sub, font=font(20), fill=(200, 220, 255, 255))
    if speed_note:
        d.text((W - 160, H - 60), speed_note, font=font(30, True), fill=(255, 255, 255, 230))
    return np.asarray(Image.alpha_composite(img, ov).convert("RGB"))
