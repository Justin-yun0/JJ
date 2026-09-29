"""Generate the mobile app (PWA) icons: python tools/make_icons.py"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "aivideo" / "server" / "static" / "icons"
FONT = ROOT / "assets" / "fonts" / "BlackHanSans-Regular.ttf"


def gradient(size: int) -> Image.Image:
    a, b = (255, 204, 51), (255, 90, 95)
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            t = (x + y) / (2 * (size - 1))
            px[x, y] = tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))
    return img


def icon(size: int, maskable: bool = False, rounded: bool = True) -> Image.Image:
    img = gradient(size).convert("RGBA")
    d = ImageDraw.Draw(img)
    scale = 0.62 if maskable else 0.8          # maskable icons keep content inside the 80% safe zone
    font = ImageFont.truetype(str(FONT), int(size * 0.44 * scale / 0.8))
    text = "JJ"
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    cx, cy = size / 2, size * 0.43
    d.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), text, font=font, fill=(17, 17, 17))
    # play triangle under the letters
    s = size * 0.095 * scale / 0.8
    ty = cy + th / 2 + s * 1.3
    d.polygon([(cx - s * 0.8, ty - s), (cx - s * 0.8, ty + s), (cx + s * 1.0, ty)], fill=(17, 17, 17))
    if rounded and not maskable:
        mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * 0.22), fill=255)
        img.putalpha(mask)
    return img


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    icon(192).save(OUT / "icon-192.png", optimize=True)
    icon(512).save(OUT / "icon-512.png", optimize=True)
    icon(512, maskable=True).save(OUT / "icon-maskable-512.png", optimize=True)
    icon(180, rounded=False).convert("RGB").save(OUT / "apple-touch-icon.png", optimize=True)
    icon(64).save(OUT / "favicon.png", optimize=True)
    print("icons written to", OUT)
