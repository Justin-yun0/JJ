"""Text rasterisation with Korean-capable fonts, wrapping, outlines, shadows, boxes and highlights.

Text images are returned as premultiplied float32 RGBA so they can be scaled/rotated and
alpha-composited without dark fringes.
"""
from __future__ import annotations

import functools
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..utils import ASSETS_DIR, has_hangul, strip_emoji

FONT_FILES = {
    "blackhan": "BlackHanSans-Regular.ttf",
    "gothic": "NanumGothic-ExtraBold.ttf",
    "gothic_r": "NanumGothic-Regular.ttf",
    "myeongjo": "NanumMyeongjo-ExtraBold.ttf",
    "pen": "NanumPenScript-Regular.ttf",
    "dohyeon": "DoHyeon-Regular.ttf",
    "dodum": "GowunDodum-Regular.ttf",
    "batang": "GowunBatang-Regular.ttf",
    "bebas": "BebasNeue-Regular.ttf",
    "osd": "VT323-Regular.ttf",
    "serif_i": "DMSerifDisplay-Italic.ttf",
}
# Latin-only display fonts -> Korean-capable substitute when the text contains Hangul
LATIN_ONLY = {"bebas": "myeongjo", "osd": "gothic", "serif_i": "batang"}
# fonts subset to the 2,350 KS X 1001 syllables -> full-coverage substitute for rarer syllables
SUBSET_FONTS = {"dodum": "gothic_r", "batang": "myeongjo"}


def _ksx1001_only(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3:
            try:
                if len(ch.encode("euc-kr")) != 2:
                    return False
            except UnicodeEncodeError:
                return False
        elif 0x3400 <= o <= 0x9FFF:     # Hanja
            return False
    return True

SYSTEM_FALLBACKS = [
    "C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/Library/Fonts/AppleGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothicExtraBold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def font_path(key: str, text: str = "") -> str:
    if has_hangul(text) and key in LATIN_ONLY:
        key = LATIN_ONLY[key]
    if key in SUBSET_FONTS and not _ksx1001_only(text):
        key = SUBSET_FONTS[key]
    path = ASSETS_DIR / "fonts" / FONT_FILES.get(key, FONT_FILES["gothic"])
    if path.exists():
        return str(path)
    fallback = ASSETS_DIR / "fonts" / FONT_FILES["gothic"]
    if fallback.exists():
        return str(fallback)
    for p in SYSTEM_FALLBACKS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("사용 가능한 한글 폰트를 찾을 수 없습니다 (assets/fonts 확인).")


@functools.lru_cache(maxsize=16)
def _font_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


@functools.lru_cache(maxsize=96)
def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    import io

    # parse the file once; each size is then a cheap FreeType instance
    return ImageFont.truetype(io.BytesIO(_font_bytes(path)), max(6, int(size)))


def _text_width(font, text: str, spacing: float) -> float:
    if not text:
        return 0.0
    return font.getlength(text) + spacing * max(0, len(text) - 1)


def wrap_text(text: str, font, max_width: float, spacing: float = 0.0, max_lines: int = 3) -> list[str]:
    """Greedy wrap on spaces (Korean 어절), character fallback for long words, then balance 2 lines."""
    text = " ".join(text.split())
    if not text:
        return []
    if _text_width(font, text, spacing) <= max_width:
        return [text]
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if _text_width(font, trial, spacing) <= max_width or not cur:
            if not cur and _text_width(font, w, spacing) > max_width:
                # break an over-long word by characters
                piece = ""
                for ch in w:
                    if _text_width(font, piece + ch, spacing) > max_width and piece:
                        lines.append(piece)
                        piece = ch
                    else:
                        piece += ch
                cur = piece
            else:
                cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) == 2 and len(words) > 2:
        # balance: choose the split that minimises the longer line
        best, best_w = lines, max(_text_width(font, ln, spacing) for ln in lines)
        for k in range(1, len(words)):
            a, b = " ".join(words[:k]), " ".join(words[k:])
            wa, wb = _text_width(font, a, spacing), _text_width(font, b, spacing)
            if max(wa, wb) <= max_width and max(wa, wb) < best_w:
                best, best_w = [a, b], max(wa, wb)
        lines = best
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [" ".join(lines[max_lines - 1:])]
    return lines


def _premultiply(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr[..., :3] *= arr[..., 3:4]
    return arr


@functools.lru_cache(maxsize=512)
def render_text(text: str, font_key: str, size: int, fill=(255, 255, 255), stroke: int = 0,
                stroke_color=(0, 0, 0), shadow: float = 0.0, box: tuple | None = None, max_width: int = 1600,
                align: str = "center", spacing: float = 0.0, line_gap: float = 0.18, highlight: tuple = (),
                highlight_color=(255, 214, 0), max_lines: int = 3, glow: float = 0.0,
                box_pad: float = 0.35, glow_color: tuple | None = None) -> np.ndarray:
    """Render text to a premultiplied RGBA float32 array.

    ``spacing`` is extra letter spacing in pixels. ``highlight`` lists word indices drawn in
    ``highlight_color`` (karaoke). ``box`` is an RGBA background drawn behind each line.
    """
    text = strip_emoji(text)
    if not text:
        return np.zeros((1, 1, 4), np.float32)
    font = get_font(font_path(font_key, text), size)
    lines = wrap_text(text, font, max_width, spacing, max_lines)
    ascent, descent = font.getmetrics()
    line_h = ascent + descent
    gap = int(line_h * line_gap)
    widths = [_text_width(font, ln, spacing) for ln in lines]
    pad_box = int(size * box_pad) if box else 0
    blur = int(size * 0.12) if shadow else 0
    glow_r = int(size * 0.35) if glow else 0
    pad = stroke + max(blur * 2 + int(size * 0.06), glow_r * 2) + pad_box + 4
    W = int(max(widths) + 2 * pad)
    H = int(len(lines) * line_h + (len(lines) - 1) * gap + 2 * pad)
    layers = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    def line_origin(i):
        x = pad + (max(widths) - widths[i]) / 2 if align == "center" else pad
        return x, pad + i * (line_h + gap)

    # word index bookkeeping for highlights
    all_words = []
    for i, ln in enumerate(lines):
        for w in ln.split(" "):
            all_words.append((i, w))

    def draw_text(draw, color_fn, with_stroke):
        widx = 0
        for i, ln in enumerate(lines):
            x, y = line_origin(i)
            for wi, w in enumerate(ln.split(" ")):
                col = color_fn(widx)
                kw = {"stroke_width": stroke, "stroke_fill": tuple(stroke_color) + (255,)} if with_stroke and stroke else {}
                if spacing:
                    cx = x
                    for ch in w:
                        draw.text((cx, y), ch, font=font, fill=col, **kw)
                        cx += font.getlength(ch) + spacing
                    x = cx + font.getlength(" ") + spacing
                else:
                    draw.text((x, y), w, font=font, fill=col, **kw)
                    x += font.getlength(w + " ")
                widx += 1

    if box:
        bl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bl)
        for i in range(len(lines)):
            x, y = line_origin(i)
            r = int(size * 0.22)
            bd.rounded_rectangle([x - pad_box, y - pad_box * 0.45, x + widths[i] + pad_box, y + line_h + pad_box * 0.45],
                                 radius=r, fill=tuple(box))
        layers = Image.alpha_composite(layers, bl)
    if glow:
        gl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gcol = tuple(glow_color or fill)
        draw_text(ImageDraw.Draw(gl), lambda _: gcol + (int(255 * min(1.0, glow)),), True)
        gl = gl.filter(ImageFilter.GaussianBlur(glow_r))
        layers = Image.alpha_composite(layers, gl)
        if glow > 0.6:   # a second, tighter pass makes neon read as a tube, not a haze
            gl2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            draw_text(ImageDraw.Draw(gl2), lambda _: gcol + (255,), True)
            gl2 = gl2.filter(ImageFilter.GaussianBlur(max(1, glow_r // 4)))
            layers = Image.alpha_composite(layers, gl2)
    if shadow:
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_text(ImageDraw.Draw(sh), lambda _: (0, 0, 0, int(255 * min(1.0, shadow))), True)
        sh = sh.filter(ImageFilter.GaussianBlur(blur))
        off = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        off.paste(sh, (int(size * 0.04), int(size * 0.06)))
        layers = Image.alpha_composite(layers, off)
    hl = set(highlight)
    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_text(ImageDraw.Draw(fg), lambda i: (tuple(highlight_color) if i in hl else tuple(fill)) + (255,), True)
    layers = Image.alpha_composite(layers, fg)
    return _premultiply(layers)


def text_size(img: np.ndarray) -> tuple[int, int]:
    return img.shape[1], img.shape[0]


def transform(img: np.ndarray, scale: float = 1.0, angle: float = 0.0) -> np.ndarray:
    if abs(scale - 1.0) < 1e-3 and abs(angle) < 1e-3:
        return img
    h, w = img.shape[:2]
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    if abs(angle) < 1e-3:
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        return cv2.resize(img, (nw, nh), interpolation=interp)
    rad = np.deg2rad(angle)
    bw = int(abs(nw * np.cos(rad)) + abs(nh * np.sin(rad))) + 2
    bh = int(abs(nw * np.sin(rad)) + abs(nh * np.cos(rad))) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += bw / 2 - w / 2
    M[1, 2] += bh / 2 - h / 2
    return cv2.warpAffine(img, M, (bw, bh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))


def blit(frame: np.ndarray, img: np.ndarray, cx: float, cy: float, alpha: float = 1.0) -> None:
    """Composite a premultiplied RGBA image centred at (cx, cy) onto an RGB uint8 frame, in place."""
    if alpha <= 0.003:
        return
    h, w = img.shape[:2]
    x0 = int(round(cx - w / 2))
    y0 = int(round(cy - h / 2))
    fh, fw = frame.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(fw, x0 + w), min(fh, y0 + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    src = img[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    roi = frame[dy0:dy1, dx0:dx1].astype(np.float32) / 255.0
    a = src[..., 3:4] * alpha
    out = src[..., :3] * alpha + roi * (1.0 - a)
    frame[dy0:dy1, dx0:dx1] = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def draw_rect(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, color, alpha: float = 1.0) -> None:
    fh, fw = frame.shape[:2]
    x0, x1 = max(0, int(x0)), min(fw, int(x1))
    y0, y1 = max(0, int(y0)), min(fh, int(y1))
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    col = np.array(color[:3], np.float32)
    frame[y0:y1, x0:x1] = np.clip(roi * (1 - alpha) + col * alpha, 0, 255).astype(np.uint8)
