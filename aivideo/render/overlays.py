"""Animated text: captions, intro titles (6 templates), chapter lower-thirds, hook text, end card."""
from __future__ import annotations


import cv2
import numpy as np

from ..styles import CaptionStyle, Style
from ..timeline import TextEvent, Timeline
from ..utils import clamp, ease_in_out_sine, ease_out_back, ease_out_cubic, ease_out_expo, has_hangul
from .templates import TemplateMixin
from .text import blit, draw_rect, render_text, transform


class TextLayer(TemplateMixin):
    def __init__(self, tl: Timeline, style: Style, W: int, H: int, lang: str = "ko"):
        self.tl, self.style, self.W, self.H = tl, style, W, H
        self.short = min(W, H)
        self.events = sorted(tl.texts, key=lambda e: e.start)
        self.lang = lang
        self.letterbox_bar = 0

    # ------------------------------------------------------------------ helpers
    def px(self, frac: float) -> int:
        return max(8, int(round(frac * self.short)))

    def _caption_img(self, text: str, cs: CaptionStyle, highlight=(), max_w=None, spacing_px=None):
        size = self.px(cs.size)
        stroke = int(size * cs.stroke)
        if max_w is None:
            # readable line length: ~max_chars Hangul glyphs (Latin glyphs are about half as wide)
            per_char = 0.95 if has_hangul(text) else 0.55
            max_w = min(self.W * cs.max_width, size * cs.max_chars * per_char + 2 * stroke)
        txt = text.upper() if cs.uppercase else text
        return render_text(txt, cs.font, size, tuple(cs.fill), stroke, tuple(cs.stroke_color), cs.shadow,
                           tuple(cs.box) if cs.box else None, int(max_w or self.W * cs.max_width), "center",
                           float(spacing_px if spacing_px is not None else size * cs.letter_spacing), 0.12,
                           tuple(highlight), tuple(cs.highlight or (255, 214, 0)), cs.max_lines,
                           float(getattr(cs, "glow", 0.0) or 0.0), 0.35,
                           tuple(cs.glow_color) if getattr(cs, "glow_color", None) else None)

    def _caption_y(self, cs: CaptionStyle, img_h: int) -> float:
        y = cs.y * self.H
        bar = self.letterbox_bar
        if bar and cs.y > 0.9:
            # cinematic subtitles sit inside the bottom letterbox bar when it is tall enough
            if bar >= img_h * 0.9:
                return self.H - bar / 2
            return self.H - bar - img_h / 2 - self.H * 0.01
        return min(y, self.H - img_h / 2 - self.H * 0.03)

    # ------------------------------------------------------------------ main
    def _draw_sticker(self, frame, ev, t):
        from .fx import draw_sticker

        draw_sticker(frame, ev, t)

    def draw(self, frame: np.ndarray, t: float) -> np.ndarray:
        for ev in self.events:
            if ev.start - 0.001 <= t < ev.end:
                fn = getattr(self, f"_draw_{ev.kind}", None)
                if fn:
                    fn(frame, ev, t)
        return frame

    def _animate_caption(self, frame, ev: TextEvent, t: float, cs: CaptionStyle, highlight=()):
        v = ev.extra if ev.kind == "story" and ev.extra else {}
        if v.get("pos"):
            from dataclasses import replace

            cs = replace(cs, animation=v.get("anim", cs.animation), size=cs.size * float(v.get("scale", 1.0)),
                         box=tuple(v["box"]) if v.get("box") else cs.box, rotate=float(v.get("tilt", 0.0)) or cs.rotate)
            if not highlight and v.get("emph") is not None:
                highlight = (int(v["emph"]),)
        local = t - ev.start
        remain = ev.end - t
        anim = cs.animation
        text = ev.text
        if anim == "typewriter":
            reveal = clamp(local / max(0.25, min(0.9, (ev.end - ev.start) * 0.4)))
            n = max(1, int(round(len(text) * reveal)))
            text = text[:n]
        img = self._caption_img(text, cs, highlight)
        alpha = 1.0
        scale = 1.0
        dy = 0.0
        if anim == "pop":
            k = clamp(local / 0.16)
            scale = 0.72 + 0.28 * ease_out_back(k, 2.2)
            alpha = clamp(local / 0.06)
        elif anim == "slide":
            k = ease_out_cubic(clamp(local / 0.35))
            dy = (1 - k) * self.H * 0.03
            alpha = k
        elif anim == "rise":
            k = ease_out_cubic(clamp(local / 0.5))
            dy = (1 - k) * self.short * 0.012
            alpha = ease_in_out_sine(clamp(local / 0.4))
        else:
            alpha = ease_in_out_sine(clamp(local / 0.18))
        if remain < 0.15:
            alpha *= clamp(remain / 0.15)
        if cs.rotate:
            img = transform(img, scale, cs.rotate)
        elif scale != 1.0:
            img = transform(img, scale)
        cy = self._caption_y(cs, img.shape[0]) + dy
        x = self.W / 2
        pos = v.get("pos")
        if pos == "top":
            cy = self.letterbox_bar + self.H * 0.06 + img.shape[0] / 2 + dy
        elif pos == "left":
            x, cy = self.W * 0.05 + img.shape[1] / 2, self.H * 0.8 - img.shape[0] / 2 + dy
        elif pos == "right":
            x, cy = self.W * 0.95 - img.shape[1] / 2, self.H * 0.62 + dy
        blit(frame, img, x, cy, alpha)

    def _draw_speech(self, frame, ev: TextEvent, t: float):
        cs = self.style.caption_for_speech()
        hl = ()
        if cs.highlight and ev.words:
            for i, (a, b, _) in enumerate(ev.words):
                if a <= t < max(b, a + 0.08):
                    hl = (i,)
                    break
        self._animate_caption(frame, ev, t, cs, hl)

    def _draw_story(self, frame, ev: TextEvent, t: float):
        self._animate_caption(frame, ev, t, self.style.captions)

    # ------------------------------------------------------------------ hook
    def _draw_hook(self, frame, ev: TextEvent, t: float):
        size = self.px(0.075 if self.W >= self.H else 0.085)
        img = render_text(ev.text, "blackhan", size, (255, 255, 255), int(size * 0.12), (0, 0, 0), 0.6, None,
                          int(self.W * 0.86), "center", 0.0, 0.1, (), (255, 214, 0), 2)
        local = t - ev.start
        k = clamp(local / 0.18)
        img = transform(img, 0.7 + 0.3 * ease_out_back(k, 2.0))
        alpha = clamp(local / 0.06) * clamp((ev.end - t) / 0.12)
        blit(frame, img, self.W / 2, self.H * (0.22 if self.W >= self.H else 0.2), alpha)

    # ------------------------------------------------------------------ titles
    def _draw_title(self, frame, ev: TextEvent, t: float):
        tpl = ev.template or self.style.intro
        getattr(self, f"_title_{tpl}", self._title_pop)(frame, ev, t)

    def _title_fonts(self, text: str):
        tf = self.style.title_font
        return tf

    def _title_impact(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        size = self.px(0.14 if self.W >= self.H else 0.12)
        img = render_text(ev.text, st.title_font, size, (255, 255, 255), int(size * 0.1), (0, 0, 0), 0.7, None,
                          int(self.W * 0.88), "center", 0.0, 0.05, (), st.accent, 2)
        land = 0.26
        k = clamp(local / land)
        scale = 2.1 - 1.1 * ease_out_expo(k)
        alpha = clamp(local / 0.07)
        sx = sy = 0.0
        if land <= local < land + 0.3:
            decay = 1 - (local - land) / 0.3
            rng = np.random.default_rng(int(local * 1000))
            sx, sy = rng.uniform(-1, 1, 2) * self.short * 0.012 * decay
        out_k = clamp((local - (dur - 0.28)) / 0.28)
        if out_k > 0:
            scale *= 1 + 0.18 * out_k
            alpha *= 1 - out_k
        cy = self.H * (0.46 if ev.sub else 0.5)
        blit(frame, transform(img, scale), self.W / 2 + sx, cy + sy, alpha)
        if land <= local < land + 0.22:  # impact flash
            w = 0.55 * (1 - (local - land) / 0.22)
            frame[:] = cv2.addWeighted(frame, 1 - w, np.full_like(frame, 255), w, 0)
        if ev.sub and local > 0.35:
            sk = ease_out_cubic(clamp((local - 0.35) / 0.3))
            ss = self.px(0.05)
            sub = render_text(ev.sub, st.subtitle_font, ss, tuple(st.accent), int(ss * 0.12), (0, 0, 0), 0.6, None,
                              int(self.W * 0.8), "center", 0.0, 0.1, (), (255, 255, 255), 1)
            blit(frame, sub, self.W / 2, cy + img.shape[0] * 0.5 + ss * 0.9 + (1 - sk) * 20, sk * (1 - out_k))

    def _title_cinematic(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        font = st.title_font if not has_hangul(ev.text) else "myeongjo"
        size = self.px(0.10 if font == "bebas" else 0.075)
        # Latin capitals love wide tracking; Hangul reads best with a light touch
        track = (0.28 + 0.14 * (local / max(dur, 1e-3))) if font == "bebas" else (0.08 + 0.08 * (local / max(dur, 1e-3)))
        spacing = int(size * track)
        text = ev.text.upper() if font == "bebas" else ev.text
        img = render_text(text, font, size, (245, 240, 232), 0, (0, 0, 0), 0.55, None, int(self.W * 0.92),
                          "center", float(spacing), 0.1, (), (255, 255, 255), 2)
        alpha = ease_in_out_sine(clamp(local / 0.9)) * clamp((ev.end - t) / 0.45)
        cy = self.H * 0.47
        blit(frame, img, self.W / 2, cy, alpha)
        if ev.sub:
            ss = self.px(0.028)
            sub = render_text(ev.sub.upper(), st.subtitle_font, ss, tuple(st.accent), 0, (0, 0, 0), 0.5, None,
                              int(self.W * 0.8), "center", float(ss * 0.35), 0.1, (), (255, 255, 255), 1)
            sa = ease_in_out_sine(clamp((local - 0.6) / 0.8)) * clamp((ev.end - t) / 0.45)
            y = cy + img.shape[0] / 2 + ss * 1.1
            blit(frame, sub, self.W / 2, y, sa)
            line_w = int(min(self.W * 0.18, sub.shape[1] * 0.35) * ease_out_cubic(clamp((local - 0.5) / 0.9)))
            if line_w > 2:
                gap = sub.shape[1] / 2 + ss * 0.6
                thick = max(1, int(self.short * 0.0018))
                for sgn in (-1, 1):
                    x_in = self.W / 2 + sgn * gap
                    x_out = x_in + sgn * line_w
                    draw_rect(frame, min(x_in, x_out), y - thick / 2, max(x_in, x_out), y + thick / 2 + 1, st.accent, sa)

    def _title_pop(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        size = self.px(0.105 if self.W >= self.H else 0.1)
        img = render_text(ev.text, st.title_font, size, (255, 255, 255), 0, (0, 0, 0), 0.55, None,
                          int(self.W * 0.86), "center", 0.0, 0.06, (), st.accent, 2)
        cy = self.H * 0.47
        # marker highlight bar wiping in behind the title
        wk = ease_out_cubic(clamp((local - 0.08) / 0.32))
        out_k = clamp((local - (dur - 0.25)) / 0.25)
        bw = img.shape[1] * 0.92 * wk
        bh = img.shape[0] * 0.34
        x0 = self.W / 2 - img.shape[1] * 0.46
        if bw > 2:
            draw_rect(frame, x0, cy + img.shape[0] * 0.08, x0 + bw, cy + img.shape[0] * 0.08 + bh, st.accent,
                      0.92 * (1 - out_k))
        k = clamp((local - 0.12) / 0.38)
        dy = (1 - ease_out_back(k, 1.6)) * self.H * 0.05
        alpha = clamp((local - 0.12) / 0.12) * (1 - out_k)
        blit(frame, img, self.W / 2, cy + dy, alpha)
        if ev.sub:
            ss = self.px(0.042)
            sub = render_text(ev.sub, st.subtitle_font, ss, (255, 255, 255), 0, (0, 0, 0), 0.7, None,
                              int(self.W * 0.8), "center", 0.0, 0.1, (), (255, 255, 255), 1)
            sa = clamp((local - 0.45) / 0.3) * (1 - out_k)
            blit(frame, sub, self.W / 2, cy + img.shape[0] * 0.5 + ss * 1.2, sa)

    def _title_soft(self, frame, ev, t):
        st = self.style
        local = t - ev.start
        if local < 0.7:  # fade up from white
            w = 1 - ease_in_out_sine(local / 0.7)
            frame[:] = cv2.addWeighted(frame, 1 - w, np.full_like(frame, 255), w, 0)
        size = self.px(0.085)
        img = render_text(ev.text, st.title_font, size, (255, 255, 255), 0, (0, 0, 0), 0.45, None,
                          int(self.W * 0.86), "center", float(size * 0.06), 0.12, (), (255, 255, 255), 2, 0.5)
        k = ease_out_cubic(clamp((local - 0.3) / 1.0))
        alpha = k * clamp((ev.end - t) / 0.5)
        cy = self.H * 0.47 + (1 - k) * self.H * 0.02
        blit(frame, img, self.W / 2, cy, alpha)
        if ev.sub:
            ss = self.px(0.04)
            sub = render_text(ev.sub, st.subtitle_font, ss, tuple(st.accent), 0, (0, 0, 0), 0.6, None,
                              int(self.W * 0.8), "center", float(ss * 0.08), 0.1, (), (255, 255, 255), 1)
            sa = ease_in_out_sine(clamp((local - 0.9) / 0.8)) * clamp((ev.end - t) / 0.5)
            blit(frame, sub, self.W / 2, cy + img.shape[0] * 0.5 + ss * 1.1, sa)

    def _title_typewriter(self, frame, ev, t):
        st = self.style
        local = t - ev.start
        size = self.px(0.12)
        reveal = clamp(local / 1.1)
        n = max(1, int(round(len(ev.text) * reveal)))
        img = render_text(ev.text[:n], st.title_font, size, (255, 250, 240), 0, (0, 0, 0), 0.6, None,
                          int(self.W * 0.86), "center", 0.0, 0.1, (), (255, 255, 255), 2)
        alpha = clamp(local / 0.1) * clamp((ev.end - t) / 0.5)
        cy = self.H * 0.46
        blit(frame, img, self.W / 2, cy, alpha)
        if ev.sub:
            ss = self.px(0.036)
            sub = render_text(ev.sub, st.subtitle_font, ss, tuple(st.accent), 0, (0, 0, 0), 0.6, None,
                              int(self.W * 0.8), "center", float(ss * 0.15), 0.1, (), (255, 255, 255), 1)
            blit(frame, sub, self.W / 2, cy + size * 0.95, clamp((local - 1.2) / 0.5) * clamp((ev.end - t) / 0.5))

    def _title_shorts(self, frame, ev, t):
        st = self.style
        local = t - ev.start
        size = self.px(0.085)
        img = render_text(ev.text, st.title_font, size, (20, 20, 20), 0, (0, 0, 0), 0.0, tuple(st.accent) + (255,),
                          int(self.W * 0.86), "center", 0.0, 0.25, (), (255, 255, 255), 2, 0.0, 0.3)
        k = clamp(local / 0.2)
        img = transform(img, 0.6 + 0.4 * ease_out_back(k, 2.0))
        alpha = clamp(local / 0.06) * clamp((ev.end - t) / 0.2)
        blit(frame, img, self.W / 2, self.H * 0.2, alpha)

    # ------------------------------------------------------------------ chapter / outro
    def _draw_chapter(self, frame, ev: TextEvent, t: float):
        fn = getattr(self, f"_chapter_{ev.template}", None)
        if fn is not None:
            fn(frame, ev, t)
            return
        self._chapter_lowerthird(frame, ev, t)

    def _chapter_lowerthird(self, frame, ev: TextEvent, t: float):
        st = self.style
        local = t - ev.start
        out_k = clamp((local - (ev.end - ev.start - 0.3)) / 0.3)
        k = ease_out_cubic(clamp(local / 0.45))
        size = self.px(0.07)
        font = "bebas" if not has_hangul(ev.text) else st.title_font
        img = render_text(ev.text.upper() if font == "bebas" else ev.text, font, size, (255, 255, 255), 0, (0, 0, 0),
                          0.65, None, int(self.W * 0.6), "left", float(size * 0.06), 0.1, (), (255, 255, 255), 1)
        x = self.W * 0.07 + img.shape[1] / 2 - (1 - k) * self.W * 0.05
        y = self.H * (0.78 if self.W >= self.H else 0.62) - self.letterbox_bar * 0.6
        alpha = k * (1 - out_k)
        bar_h = img.shape[0] * 0.62
        draw_rect(frame, self.W * 0.07 - self.short * 0.022, y - bar_h / 2, self.W * 0.07 - self.short * 0.012,
                  y + bar_h / 2 + (self.px(0.03) * 1.6 if ev.sub else 0), st.accent, alpha)
        blit(frame, img, x, y, alpha)
        if ev.sub:
            ss = self.px(0.03)
            sub = render_text(ev.sub, st.subtitle_font if st.subtitle_font != "blackhan" else "gothic", ss,
                              (235, 235, 235), 0, (0, 0, 0), 0.7, None, int(self.W * 0.6), "left", 0.0, 0.1, (),
                              (255, 255, 255), 1)
            blit(frame, sub, self.W * 0.07 + sub.shape[1] / 2 - (1 - k) * self.W * 0.03,
                 y + img.shape[0] * 0.45 + ss * 0.5, alpha)

    def _draw_outro(self, frame, ev: TextEvent, t: float):
        fn = getattr(self, f"_outro_{ev.template}", None)
        if fn is not None:
            fn(frame, ev, t)
            return
        self._outro_thanks(frame, ev, t)

    def _outro_thanks(self, frame, ev: TextEvent, t: float):
        st = self.style
        local = t - ev.start
        k = ease_out_cubic(clamp(local / 0.6))
        alpha = k * clamp((ev.end - t) / 0.5)
        size = self.px(0.08 if st.name in ("viral", "shorts") else 0.065)
        font = st.title_font if st.title_font != "bebas" or not has_hangul(ev.text) else "myeongjo"
        stroke = int(size * 0.08) if st.name in ("viral", "shorts") else 0
        img = render_text(ev.text, font, size, (255, 255, 255), stroke, (0, 0, 0), 0.6, None, int(self.W * 0.84),
                          "center", float(size * (0.05 if font in ("myeongjo", "bebas") else 0)), 0.12, (),
                          (255, 255, 255), 2)
        cy = self.H * 0.45 + (1 - k) * self.H * 0.03
        blit(frame, img, self.W / 2, cy, alpha)
        if ev.sub:
            ss = self.px(0.036)
            pill = render_text(ev.sub, "gothic", ss, (255, 255, 255), 0, (0, 0, 0), 0.0, (230, 33, 23, 235),
                               int(self.W * 0.8), "center", 0.0, 0.1, (), (255, 255, 255), 1, 0.0, 0.6)
            pk = ease_out_back(clamp((local - 0.5) / 0.35), 1.8)
            pa = clamp((local - 0.5) / 0.15) * clamp((ev.end - t) / 0.5)
            blit(frame, transform(pill, max(0.01, 0.6 + 0.4 * pk)), self.W / 2, cy + img.shape[0] / 2 + ss * 1.6, pa)
