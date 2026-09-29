"""The AI director: turns analysed media + a music grid into a beat-synced edit (Timeline).

Editing rules applied here (the "learned" patterns described in styles.py):
* cold-open hook with the strongest moments for retention styles
* the content "drops" exactly on the downbeat where the music's body starts
* every cut lands on a beat; shots get shorter in high-energy sections
* varied transitions, never the same fancy transition twice in a row, bigger ones on section changes
* Ken Burns moves that travel toward faces/subjects, alternating direction; punch-ins on strong beats
* talking clips keep whole sentences, silences are removed (jump cuts hidden with punch-in zooms)
* captions: speech (word-timed), story captions, chapter lower-thirds, title, outro/CTA
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .analysis import best_windows
from .audio.composer import MusicResult, Section
from .media import MediaItem
from .styles import DEFAULT_TRANSITION_TIME, Style
from .timeline import Clip, Motion, SfxEvent, TextEvent, Timeline, Transition
from .utils import log, weighted_choice

MOVING_TRANSITIONS = {"whip", "slide", "zoom_in", "zoom_out"}
AUTO_MAX_SECONDS = 300


@dataclass
class Shot:
    item: MediaItem
    src_start: float = 0.0
    src_end: float = 0.0
    desired: float = 2.5
    fixed: bool = False            # speech shots keep their natural length
    speech: bool = False
    words: list = field(default_factory=list)
    speed: float = 1.0
    score: float = 0.5
    role: str = "body"
    group: int = -1                # consecutive speech chunks of the same file share a group

    @property
    def kind(self) -> str:
        return self.item.kind


@dataclass
class Plan:
    """Creative decisions from the AI (Claude) or the offline heuristics."""
    title: str = ""
    subtitle: str = ""
    outro_text: str = ""
    outro_sub: str = ""
    hook_text: str = ""
    order: list = field(default_factory=list)
    captions: dict = field(default_factory=dict)       # item_id -> text
    chapters: dict = field(default_factory=dict)       # item_id -> (title, sub)
    intro_item: int | None = None
    thumbnail_item: int | None = None
    thumbnail_text: str = ""
    youtube: dict = field(default_factory=dict)
    style: str = ""
    music_genre: str = ""
    source: str = "heuristic"


class Director:
    def __init__(self, items: list[MediaItem], style: Style, settings, plan: Plan, rng: np.random.Generator,
                 width: int, height: int):
        self.items = items
        self.style = style
        self.settings = settings
        self.plan = plan
        self.rng = rng
        self.W, self.H = width, height
        self.aspect = width / height

    # ------------------------------------------------------------------ shots
    def make_shots(self) -> list[Shot]:
        st = self.style
        shots: list[Shot] = []
        group = 0
        want_speech = self.settings.captions in ("auto", "speech") or True
        for item in self.ordered_items():
            if item.kind == "image":
                d = st.avg_shot * (0.85 + 0.35 * item.score) * float(self.rng.uniform(0.9, 1.1))
                shots.append(Shot(item, desired=d, score=item.score))
                continue
            if item.speech and item.speech_ratio >= 0.2 and want_speech:
                chunks = self._speech_chunks(item)
                for (a, b, words) in chunks:
                    shots.append(Shot(item, a, b, desired=b - a, fixed=True, speech=True, words=words,
                                      score=item.score + 0.2, group=group))
                group += 1
                continue
            base = st.avg_shot * st.video_mult * (0.9 + 0.4 * item.score)
            speed = 1.0
            if st.slow_motion and item.fps >= 48 and item.motion > 0.008:
                speed = 0.5
            src_len = base * speed
            n_seg = int(np.clip(round(item.duration / max(1.0, src_len * 3.5)), 1, 3))
            windows = best_windows(item, min(item.duration, src_len + 0.6), n_seg)
            windows = self._diverse(item, windows)
            for (a, b) in windows:
                usable = b - a
                shots.append(Shot(item, a, b, desired=min(base, usable / speed), speed=speed,
                                  score=item.score))
        return shots

    def _diverse(self, item: MediaItem, windows):
        """Drop highlight windows that look the same as an earlier one (static camera, same scene)."""
        hashes = getattr(item, "sample_hashes", None) or []
        if len(windows) <= 1 or not hashes:
            return windows
        times = np.array(item.sample_times)
        keep, seen = [], []
        for a, b in windows:
            k = int(np.argmin(np.abs(times - (a + b) / 2)))
            h = int(hashes[k])
            if any(bin(h ^ s).count("1") <= 10 for s in seen):
                continue
            seen.append(h)
            keep.append((a, b))
        return keep or windows[:1]

    def _speech_chunks(self, item: MediaItem):
        segs = sorted(item.speech, key=lambda s: s["start"])
        chunks = []
        cur = None
        for s in segs:
            words = s.get("words") or [{"start": s["start"], "end": s["end"], "word": s["text"]}]
            if cur and s["start"] - cur[1] < 0.6:
                cur[1] = s["end"]
                cur[2].extend(words)
            else:
                if cur:
                    chunks.append(cur)
                cur = [s["start"], s["end"], list(words)]
        if cur:
            chunks.append(cur)
        out = []
        for a, b, words in chunks:
            a = max(0.0, a - 0.15)
            b = min(item.duration, b + 0.25)
            if b - a >= 0.6:
                out.append((a, b, words))
        return out

    def ordered_items(self) -> list[MediaItem]:
        items = list(self.items)
        intro = self.intro_item()
        if intro is not None and intro.kind == "image" and len(items) >= 6 and self.settings.intro:
            items = [i for i in items if i.id != intro.id]   # don't show the title-card photo twice
        mode = self.settings.order
        if mode == "shuffle":
            self.rng.shuffle(items)
            return items
        if mode == "name":
            return sorted(items, key=lambda i: i.name.lower())
        if mode == "auto" and self.plan.order:
            rank = {iid: k for k, iid in enumerate(self.plan.order)}
            return sorted(items, key=lambda i: (rank.get(i.id, 10_000), i.timestamp or datetime.min, i.name))
        return sorted(items, key=lambda i: (i.timestamp or datetime.min, i.name))

    # ------------------------------------------------------------------ duration budget
    def budget(self, shots: list[Shot], fixed_seconds: float) -> list[Shot]:
        """Fit the shot list to a requested total duration (drop weakest shots / rescale)."""
        target = self.settings.duration
        if not target and sum(s.desired for s in shots) + fixed_seconds > AUTO_MAX_SECONDS:
            # hundreds of photos: keep the strongest shots so the video stays watchable
            target = AUTO_MAX_SECONDS
            log.info("자동 길이 제한: 가장 좋은 장면 위주로 약 %d분 분량으로 편집합니다 (-d 옵션으로 변경 가능)",
                     AUTO_MAX_SECONDS // 60)
        if self.style.max_duration:
            target = min(target or self.style.max_duration, self.style.max_duration)
        if not target:
            return shots
        body_target = max(3.0, target - fixed_seconds)
        total = sum(s.desired for s in shots)
        if total > body_target * 1.15:
            # drop the weakest variable shots, keeping at least a few
            order = sorted([s for s in shots if not s.fixed], key=lambda s: s.score)
            keep = set(id(s) for s in shots)
            for s in order:
                if total <= body_target * 1.1 or len(keep) <= 3:
                    break
                keep.discard(id(s))
                total -= s.desired
            shots = [s for s in shots if id(s) in keep]
            # speech alone may still exceed the target: trim trailing speech chunks
            while sum(s.desired for s in shots) > body_target * 1.35 and len(shots) > 1:
                shots.pop()
        total = sum(s.desired for s in shots)
        var = sum(s.desired for s in shots if not s.fixed)
        fixed = total - var
        if var > 0:
            scale = float(np.clip((body_target - fixed) / var, 0.55, 1.8))
            for s in shots:
                if not s.fixed:
                    s.desired *= scale
        return shots

    # ------------------------------------------------------------------ main
    def build(self, music_factory) -> tuple[Timeline, MusicResult | None]:
        st = self.style
        s = self.settings
        shots = self.make_shots()
        if not shots:
            raise ValueError("사용할 수 있는 사진/영상이 없습니다.")
        bpm = music_factory.bpm_hint()
        bar = 240.0 / bpm
        use_hook = st.hook and len([x for x in shots if not x.speech]) >= 5 and s.intro
        hook_bars = max(1, int(round(3.4 / bar))) if use_hook else 0
        # the title card needs ~3 s to read comfortably; always a whole number of bars
        intro_bars = 0 if (not s.intro or st.intro == "shorts") else max(1, int(math.ceil(2.9 / bar)))
        outro_bars = max(1, int(round(3.2 / bar))) if s.outro else 1
        tail = music_factory.tail
        fixed_seconds = (hook_bars + intro_bars + outro_bars) * bar + tail
        shots = self.budget(shots, fixed_seconds)
        body_len = max(sum(x.desired for x in shots), min(4.0, 1.2 * len(shots)) if shots else 4.0, bar)
        body_bars = max(1, int(round(body_len / bar)))
        music = music_factory.make(hook_bars, intro_bars, body_bars, outro_bars)
        grid = MusicGrid.from_result(music, bpm, hook_bars + intro_bars + body_bars + outro_bars, tail)
        h_end = grid.bar_time(hook_bars)
        i_end = grid.bar_time(hook_bars + intro_bars)
        b_end = grid.bar_time(hook_bars + intro_bars + body_bars)
        total = grid.duration
        tl = Timeline(self.W, self.H, self.settings.fps, total, style=st.name)
        tl.grade = st.grade.__dict__.copy()
        tl.beats = [float(b) for b in grid.beats]
        tl.body_range = (i_end, b_end)
        self._clip_id = 0

        # ---- hook (cold open)
        if hook_bars:
            self._layout_hook(tl, shots, 0.0, h_end, grid)
        # ---- intro title card
        intro_clip = None
        if intro_bars:
            intro_clip = self._intro_clip(tl, shots, h_end, i_end)
        # ---- body
        body_clips = self._layout_body(tl, shots, i_end, b_end, grid)
        # ---- outro: the last body shot keeps going, blurs and darkens under the end card
        if body_clips:
            last = body_clips[-1]
            last.end = total
            last.body_end = total
            last.effects["outro_from"] = b_end
            last.motion = self._motion_for(last, total - last.start, last_index=True)
        # ---- transitions between consecutive clips
        seq = [c for c in tl.clips]
        seq.sort(key=lambda c: c.body_start)
        self._make_transitions(tl, seq, grid, intro_clip)
        # ---- text layers
        self._texts(tl, body_clips, h_end, i_end, b_end, total, intro_clip)
        # ---- beat bumps and sfx
        self._bumps(tl, grid, body_clips)
        self._sfx(tl, h_end, i_end)
        tl.fade_out = min(1.2, tail * 0.5 + 0.2)
        # cinematic/typewriter intros rise from black; "soft" fades up from white inside its title template
        tl.fade_in = 0.6 if st.intro in ("cinematic", "typewriter") and intro_bars else 0.0
        tl.meta = {"title": self.plan.title, "subtitle": self.plan.subtitle, "bpm": grid.bpm,
                   "sections": [(x.name, round(x.start, 2), round(x.end, 2)) for x in grid.sections],
                   "music": getattr(music, "genre", "none") if music is not None else "none",
                   "key": getattr(music, "key", "") if music is not None else ""}
        return tl, music

    # ------------------------------------------------------------------ layout helpers
    def _new_clip(self, shot: Shot, start: float, end: float, role: str) -> Clip:
        item = shot.item
        clip = Clip(id=self._clip_id, item_id=item.id, kind=item.kind, path=item.path, start=start, end=end,
                    src_start=shot.src_start, speed=shot.speed, focus=tuple(item.focus), subject=tuple(item.subject),
                    src_size=(item.width, item.height), role=role, speech=shot.speech, body_start=start,
                    body_end=end)
        self._clip_id += 1
        clip.fit = self._fit_mode(item)
        clip.grade = {"luma": item.luma_median, "mean_rgb": list(item.mean_rgb)}
        if item.kind == "video" and item.has_audio:
            if shot.speech:
                clip.audio_gain = 1.0
            elif self.settings.original_audio is not None:
                clip.audio_gain = self.settings.original_audio
            else:
                clip.audio_gain = 0.28 if self.settings.music != "none" else 0.9
        clip.motion = self._motion_for(clip, end - start)
        return clip

    def _fit_mode(self, item: MediaItem) -> str:
        r = (item.width / max(1, item.height)) / self.aspect
        if 0.7 <= r <= 1.4:   # e.g. 4:3 or 3:2 photos in 16:9 -> crop, like a human editor would
            return "cover"
        if r < 0.7:
            # taller than the frame: crop only if the faces/subject still fit, else blurred fill
            x0, y0, x1, y1 = item.subject
            if item.faces and (y1 - y0) <= r * 1.02:
                return "cover"
            return "blur"
        # the source is wider than the frame
        x0, y0, x1, y1 = item.subject
        crop_w = 1.0 / r
        if item.kind == "video":
            return "cover" if (x1 - x0) <= crop_w * 1.05 else "blur"
        return "pan" if r <= 3.4 else ("cover" if (x1 - x0) <= crop_w else "blur")

    def _motion_for(self, clip: Clip, dur: float, last_index: bool = False) -> Motion:
        st = self.style
        rng = self.rng
        amt = st.kb_zoom * float(np.clip(dur / 3.0, 0.55, 1.7))
        fx, fy = clip.focus
        if clip.kind == "video":
            if clip.speech:
                return Motion("static", 1.0, 1.0, fx, fy, fx, fy)
            z1 = 1.0 + min(0.06, amt * 0.5)
            return Motion("zoom_in", 1.0, z1, 0.5, 0.5, 0.5 + (fx - 0.5) * 0.3, 0.5 + (fy - 0.5) * 0.3)
        if last_index:
            return Motion("zoom_out", 1.0 + amt * 1.2, 1.0, fx, fy, 0.5, 0.5, ease="out_cubic")
        if clip.fit == "pan":
            direction = 1 if fx >= 0.5 else -1
            if rng.random() < 0.35:
                direction *= -1
            a, b = (0.0, 1.0) if direction > 0 else (1.0, 0.0)
            return Motion("pan", 1.0, 1.0 + amt * 0.3, a, 0.5, b, 0.5, ease="sine")
        if clip.fit == "blur":
            return Motion("zoom_in", 1.0, 1.0 + amt * 0.6, 0.5, 0.5, 0.5, 0.5)
        kinds = ["zoom_in", "zoom_out", "pan"]
        last = getattr(self, "_last_motion", None)
        weights = {"zoom_in": 0.45, "zoom_out": 0.3, "pan": 0.25}
        if last in weights:
            weights[last] *= 0.35
        kind = weighted_choice(rng, weights)
        self._last_motion = kind
        if kind == "zoom_in":
            return Motion("zoom_in", 1.0, 1.0 + amt, 0.5, 0.5, fx, fy)
        if kind == "zoom_out":
            return Motion("zoom_out", 1.0 + amt, 1.0, fx, fy, 0.5, 0.5)
        z = 1.0 + amt
        slack = (1 - 1 / z) / 2
        horizontal = self.aspect >= 1.0 or rng.random() < 0.3
        if horizontal:
            d = slack * 0.9 * (1 if fx >= 0.5 else -1) * (1 if rng.random() < 0.75 else -1)
            return Motion("pan", z, z, 0.5 - d, fy, 0.5 + d, fy, ease="sine")
        d = slack * 0.9 * (1 if fy >= 0.5 else -1)
        return Motion("pan", z, z, fx, 0.5 - d, fx, 0.5 + d, ease="sine")

    def _layout_hook(self, tl: Timeline, shots: list[Shot], t0: float, t1: float, grid: "MusicGrid"):
        cands = sorted([s for s in shots if not s.speech], key=lambda s: -s.score)
        picked: list[Shot] = []
        used = set()
        for s in cands:
            if s.item.id in used:
                continue
            picked.append(s)
            used.add(s.item.id)
            if len(picked) >= 4:
                break
        beats = [b for b in grid.beats if t0 - 1e-6 <= b <= t1 + 1e-6]
        n = len(picked)
        if n == 0:
            return
        per = max(1, (len(beats) - 1) // n)
        times = [beats[min(k * per, len(beats) - 1)] for k in range(n)] + [t1]
        for k, s in enumerate(picked):
            hs = Shot(s.item, s.src_start, s.src_end, desired=times[k + 1] - times[k], speed=s.speed, score=s.score)
            if s.kind == "video":
                hs.src_start = max(0.0, s.item.best_time - 0.3)
            clip = self._new_clip(hs, times[k], times[k + 1], "hook")
            clip.motion.punch = 0.14
            clip.audio_gain = 0.0
            tl.clips.append(clip)

    def intro_item(self) -> MediaItem | None:
        if getattr(self, "_intro_item", None) is not None:
            return self._intro_item
        if self.style.intro == "shorts":
            return None
        item = None
        if self.plan.intro_item is not None:
            item = next((i for i in self.items if i.id == self.plan.intro_item), None)
        if item is None and self.items:
            # an attractive, frame-filling establishing image works best behind a title
            def key(i: MediaItem):
                fit = self._fit_mode(i)
                return (i.score + (0.12 if fit == "cover" else -0.25 if fit == "blur" else 0.0)
                        + (0.06 if i.kind == "image" else 0) - (0.08 if len(i.faces) >= 2 else 0))
            item = max(self.items, key=key)
        self._intro_item = item
        return item

    def _intro_clip(self, tl: Timeline, shots: list[Shot], t0: float, t1: float) -> Clip:
        item = self.intro_item()
        shot = Shot(item, max(0.0, item.best_time - 0.5) if item.kind == "video" else 0.0, desired=t1 - t0)
        clip = self._new_clip(shot, t0, t1, "intro")
        clip.audio_gain = 0.0
        tpl = self.style.intro
        z = 1.0 + max(0.06, self.style.kb_zoom * 0.8)
        clip.motion = Motion("zoom_in", 1.0, z, 0.5, 0.5, 0.5 + (clip.focus[0] - 0.5) * 0.3,
                             0.5 + (clip.focus[1] - 0.5) * 0.3, ease="out_cubic" if tpl == "impact" else "smooth")
        clip.effects["darken"] = {"impact": 0.45, "cinematic": 0.4, "pop": 0.22, "soft": 0.3,
                                  "typewriter": 0.38}.get(tpl, 0.3)
        clip.effects["blur"] = {"impact": 0.35, "soft": 0.25, "typewriter": 0.5}.get(tpl, 0.0)
        tl.clips.append(clip)
        return clip

    def _layout_body(self, tl: Timeline, shots: list[Shot], t0: float, t1: float, grid: "MusicGrid") -> list[Clip]:
        st = self.style
        n = len(shots)
        span = t1 - t0
        beat = 60.0 / grid.bpm
        # energy-weighted desired lengths, normalised to the span
        acc = t0
        weights = []
        for s in shots:
            e = grid.energy_at(acc)
            f = 1.0 + st.energy_contrast * (0.6 - e)
            w = s.desired if s.fixed else s.desired * f
            weights.append(w)
            acc += w
        fixed_total = sum(s.desired for s in shots if s.fixed)
        var_total = sum(w for s, w in zip(shots, weights) if not s.fixed)
        scale = max(0.2, (span - fixed_total) / var_total) if var_total > 0 else 1.0
        if var_total == 0 and fixed_total > 0:
            scale = 1.0
        targets = [w if s.fixed else w * scale for s, w in zip(shots, weights)]
        if var_total == 0:
            k = span / max(1e-6, fixed_total)
            targets = [w * k for w in targets]
        beats = [b for b in grid.beats if t0 - 1e-6 <= b <= t1 + 1e-6]
        downs = set(round(x, 3) for x in grid.downbeats)
        min_len = max(st.min_shot, beat * 0.95)
        clips = []
        cur = t0
        cum_target = t0
        for idx, (s, d) in enumerate(zip(shots, targets)):
            remaining = n - idx - 1
            cum_target += d
            if remaining == 0:
                end = t1
            else:
                latest = t1 - remaining * min_len
                if s.fixed:
                    # speech: end on the first beat after the sentence (footage permitting)
                    after = [b for b in beats if b >= cur + d - 0.05]
                    end = after[0] if after else cur + d
                    if end - (cur + d) > beat * 0.75:
                        end = cur + d
                else:
                    cands = [b for b in beats if cur + min_len - 1e-6 <= b <= latest + 1e-6]
                    if cands:
                        def cost(b):
                            c = abs(b - cum_target)
                            if round(b, 3) in downs:
                                c -= beat * 0.35
                            return c
                        end = min(cands, key=cost)
                    else:
                        end = min(latest, cur + max(min_len, d))
                end = float(np.clip(end, cur + 0.2, max(cur + 0.2, latest)))
            clip = self._new_clip(s, cur, end, "body")
            if s.fixed:
                clip.effects["group"] = s.group
            if s.kind == "video" and s.speed == 1.0:
                usable = s.item.duration - s.src_start
                if usable < (end - cur) and not s.fixed:
                    clip.src_start = max(0.0, s.item.duration - (end - cur) - 0.05)
            # punch-in on strong beats (retention trick)
            if st.punch_in and not s.speech and self.rng.random() < st.punch_in and round(cur, 3) in downs:
                clip.motion.punch = 0.10
            clips.append(clip)
            tl.clips.append(clip)
            cur = end
        # jump-cut punch-ins between consecutive speech chunks of the same file
        prev_group, toggle = None, False
        for c in clips:
            g = c.effects.get("group")
            if g is not None and g == prev_group:
                toggle = not toggle
                if toggle:
                    c.motion = Motion("static", 1.12, 1.12, c.focus[0], c.focus[1], c.focus[0], c.focus[1])
            else:
                toggle = False
            prev_group = g
        return clips

    # ------------------------------------------------------------------ transitions
    def _make_transitions(self, tl: Timeline, seq: list[Clip], grid: "MusicGrid", intro_clip: Clip | None):
        st = self.style
        weights = dict(st.transitions)
        times = dict(DEFAULT_TRANSITION_TIME)
        times.update(st.transition_time)
        prev_kind = None
        section_starts = [round(x.start, 3) for x in grid.sections]
        for a, b in zip(seq, seq[1:]):
            boundary = b.body_start
            if a.role == "hook" and b.role == "hook":
                kind = "cut"
            elif a.role == "hook":
                kind = "flash" if st.intro != "cinematic" else "dip_black"
            elif a.role == "intro":
                kind = st.big_transition if st.big_transition != "cut" else "flash"
            elif a.speech and b.speech and a.effects.get("group") == b.effects.get("group"):
                kind = "cut"
            elif a.speech or b.speech:
                kind = "crossfade" if "crossfade" in weights and self.rng.random() < 0.4 else "cut"
            elif round(boundary, 3) in section_starts:
                kind = st.big_transition
            else:
                excl = (prev_kind,) if prev_kind and prev_kind != "cut" else ()
                kind = weighted_choice(self.rng, weights, exclude=excl)
            dur = times.get(kind, 0.5) if kind != "cut" else 0.0
            if kind != "cut":
                # scale by tempo a little and never eat more than 40% of either shot
                limit = 0.42 * min(a.body_end - a.body_start, b.body_end - b.body_start)
                dur = min(dur, limit)
                if dur < 0.12:
                    kind, dur = "cut", 0.0
            prev_kind = kind
            if kind == "cut":
                continue
            half = dur / 2
            tr = Transition(kind, boundary - half, boundary + half, a.id, b.id,
                            direction=int(self.rng.choice([-1, 1])))
            a.end = max(a.end, boundary + half)
            b.start = min(b.start, boundary - half)
            if b.kind == "video":
                b.src_start = max(0.0, b.src_start - half * b.speed)
            a.effects["audio_fade_out"] = dur
            b.effects["audio_fade_in"] = dur
            tl.transitions.append(tr)

    # ------------------------------------------------------------------ text
    def _texts(self, tl: Timeline, body: list[Clip], h_end: float, i_end: float, b_end: float, total: float,
               intro_clip: Clip | None):
        st = self.style
        plan = self.plan
        cap_mode = self.settings.captions
        # title
        if intro_clip is not None and plan.title:
            tl.texts.append(TextEvent("title", intro_clip.body_start, intro_clip.body_end, plan.title, plan.subtitle,
                                      template=st.intro))
        elif st.intro == "shorts" and plan.title and self.settings.intro:
            tl.texts.append(TextEvent("title", 0.0, min(b_end, max(2.6, h_end + 1.8)), plan.title, plan.subtitle,
                                      template="shorts"))
        if h_end > 0 and plan.hook_text and st.intro != "shorts":
            tl.texts.append(TextEvent("hook", 0.15, h_end - 0.1, plan.hook_text, template="hook"))
        # speech captions
        speech_spans = []
        if cap_mode in ("auto", "speech"):
            for c in body:
                if not c.speech:
                    continue
                item = next(i for i in self.items if i.id == c.item_id)
                words = []
                for seg in item.speech:
                    for w in seg.get("words") or [{"start": seg["start"], "end": seg["end"], "word": seg["text"]}]:
                        t0 = c.start + (w["start"] - c.src_start) / c.speed
                        t1 = c.start + (w["end"] - c.src_start) / c.speed
                        if t0 >= c.start - 0.05 and t1 <= c.end + 0.2 and t0 < min(c.end, b_end + 0.5):
                            words.append((max(t0, c.start), min(t1, c.end), w["word"].strip()))
                if words:
                    speech_spans.append((words[0][0], words[-1][1]))
                for ev in group_words(words, st.caption_for_speech()):
                    tl.texts.append(ev)
        tl.speech_spans = speech_spans
        # story captions & chapters
        if cap_mode in ("auto", "story") and st.story_captions != "none":
            last_t = -10.0
            speech_times = [(ev.start, ev.end) for ev in tl.texts if ev.kind == "speech"]
            seen_items = set()
            for idx, c in enumerate(body):
                if c.item_id in seen_items:
                    continue
                seen_items.add(c.item_id)
                chapter = plan.chapters.get(c.item_id)
                if chapter:
                    title, sub = chapter
                    tl.texts.append(TextEvent("chapter", c.body_start + 0.1, min(c.body_start + 2.8, b_end - 0.2),
                                              title, sub, template=st.name))
                    last_t = c.body_start + 2.8
                    continue
                text = plan.captions.get(c.item_id)
                if not text or c.speech:
                    continue
                start = c.body_start + 0.12
                if start - last_t < 2.6:
                    continue
                if any(a < start + 2 and b > start for a, b in speech_times):
                    continue
                nxt = body[idx + 1].body_start if idx + 1 < len(body) else b_end
                end = min(max(nxt, start + 2.2), start + 3.6, b_end - 0.1)
                if end - start < 1.2:
                    continue
                tl.texts.append(TextEvent("story", start, end, text, template=st.name))
                last_t = end
        # outro / end card
        if self.settings.outro and plan.outro_text:
            tl.texts.append(TextEvent("outro", b_end + 0.35, total - 0.35, plan.outro_text,
                                      plan.outro_sub if st.outro_cta else "", template=st.name))
        tl.texts.sort(key=lambda e: e.start)

    # ------------------------------------------------------------------ bumps & sfx
    def _bumps(self, tl: Timeline, grid: "MusicGrid", body: list[Clip]):
        if not self.style.beat_bumps:
            return
        tr_windows = [(t.start - 0.1, t.end + 0.1) for t in tl.transitions]
        speech = [(c.start, c.end) for c in body if c.speech]
        a, b = tl.body_range
        for t in grid.downbeats:
            if not (a + 0.2 < t < b - 0.2):
                continue
            if grid.energy_at(t) < 0.9:
                continue
            if any(x <= t <= y for x, y in tr_windows + speech):
                continue
            tl.bumps.append(float(t))

    def _sfx(self, tl: Timeline, h_end: float, i_end: float):
        st = self.style
        if not self.settings.sfx:
            return
        for tr in tl.transitions:
            mid = (tr.start + tr.end) / 2
            if tr.kind in MOVING_TRANSITIONS and st.whoosh > 0:
                tl.sfx.append(SfxEvent(mid, "whoosh", 0.55 * st.whoosh, max(0.3, min(0.6, tr.duration * 1.4)),
                                       tr.direction))
            elif tr.kind == "glitch" and st.whoosh > 0:
                tl.sfx.append(SfxEvent(mid, "glitch", 0.4 * st.whoosh))
            elif tr.kind == "flash" and st.whoosh > 0:
                tl.sfx.append(SfxEvent(mid, "whoosh", 0.4 * st.whoosh, 0.35, 1))
        title = next((t for t in tl.texts if t.kind == "title"), None)
        if title and st.impact > 0:
            kind = "impact" if st.intro in ("impact", "shorts", "pop") else "soft"
            tl.sfx.append(SfxEvent(title.start + (0.12 if kind == "impact" else 0.3), kind, 0.6 * st.impact))
        if st.captions.animation == "pop" and st.whoosh > 0:
            for ev in tl.texts:
                if ev.kind == "story":
                    tl.sfx.append(SfxEvent(ev.start, "pop", 0.35))


# ---------------------------------------------------------------------- captions grouping

_PUNCT = (".", "?", "!", ",", "…", "。", "~")


def group_words(words: list[tuple], cs) -> list[TextEvent]:
    """Group word timings into caption events respecting max words/chars and natural pauses."""
    events: list[TextEvent] = []
    cur: list[tuple] = []

    def flush():
        if not cur:
            return
        text = " ".join(w[2] for w in cur).strip()
        if text:
            events.append(TextEvent("speech", cur[0][0], cur[-1][1] + 0.25, text,
                                    words=[(a, b, w) for a, b, w in cur]))
        cur.clear()

    max_chars = cs.max_chars * cs.max_lines
    for w in words:
        if not w[2]:
            continue
        if cur:
            gap = w[0] - cur[-1][1]
            length = sum(len(x[2]) + 1 for x in cur) + len(w[2])
            if gap > 0.45 or len(cur) >= cs.max_words or length > max_chars or cur[-1][2].endswith(_PUNCT):
                flush()
        cur.append(w)
    flush()
    for a, b in zip(events, events[1:]):
        a.end = min(a.end, b.start)
    for e in events:
        e.end = max(e.end, e.start + 0.35)
    return events


# ---------------------------------------------------------------------- music grid

class MusicGrid:
    def __init__(self, bpm: float, beats: np.ndarray, downbeats: np.ndarray, sections: list[Section],
                 duration: float, bar_times: np.ndarray):
        self.bpm = bpm
        self.beats = beats
        self.downbeats = downbeats
        self.sections = sections
        self.duration = duration
        self._bars = bar_times

    def bar_time(self, k: int) -> float:
        if k < len(self._bars):
            return float(self._bars[k])
        bar = 240.0 / self.bpm
        return float(self._bars[-1] + (k - len(self._bars) + 1) * bar)

    def energy_at(self, t: float) -> float:
        for s in self.sections:
            if s.start <= t < s.end:
                return s.energy
        return 0.6

    @staticmethod
    def from_result(music: MusicResult | None, bpm: float, total_bars: int, tail: float) -> "MusicGrid":
        bar = 240.0 / bpm
        if music is None:
            beats = np.arange(total_bars * 4 + 1) * (60.0 / bpm)
            downs = np.arange(total_bars + 1) * bar
            return MusicGrid(bpm, beats, downs, [Section("chorus", total_bars, 0.7, 0.0, total_bars * bar)],
                             total_bars * bar + tail, downs)
        if music.generated:
            return MusicGrid(music.bpm, music.beats, music.downbeats, music.sections, music.duration,
                             music.downbeats)
        # user music: bar k is the k-th detected downbeat (extrapolated past the end)
        downs = np.asarray(music.downbeats, dtype=float)
        if len(downs) == 0 or downs[0] > bar * 0.75:
            downs = np.concatenate([[0.0], downs])
        else:
            downs[0] = 0.0
        need = total_bars + 1
        if len(downs) < need:
            extra = downs[-1] + bar * np.arange(1, need - len(downs) + 1)
            downs = np.concatenate([downs, extra])
        beats = np.asarray(music.beats, dtype=float)
        return MusicGrid(music.bpm, beats, downs, music.sections, music.duration, downs)
