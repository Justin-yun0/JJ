"""The AI director: turns analysed media + music into a beat-synced, chaptered edit (Timeline).

Editing rules applied here (patterns common to high-view YouTube vlogs, see styles.py):
* an optional cold open: a spoken line from later in the video (natural sound, before the
  music starts) or a fast montage of the strongest moments
* a title card; for travel edits a beat-cut "photo dump" montage that lands on the title
* chapters ("중간 넘김") by day, time of day, place/scene or folder, each opened by a short card
  or an overlay; long videos change to a new song every one to two minutes, on a chapter break
* every cut lands on a beat; shots get shorter in high-energy sections; runs of photos become
  beat-flash montages or split-screen collages; long walking/driving clips become timelapses
* varied transitions (never the same fancy one twice in a row), bigger ones on section changes
* Ken Burns moves toward faces/subjects, punch-ins on strong beats, optional handheld shake
* talking clips keep whole sentences, silences removed (jump cuts hidden with punch-ins),
  J-cuts bring the voice in just before the picture
* captions: speech (word-timed), story captions, chapter titles, date stamps, end card
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .analysis import best_windows
from .audio.composer import MusicResult, Section
from .media import MediaItem
from .styles import CHAPTER_CARD_STYLES, DEFAULT_TRANSITION_TIME, MAX_DURATION, Style
from .timeline import Clip, Motion, SfxEvent, TextEvent, Timeline, Transition
from .utils import log, weighted_choice

MOVING_TRANSITIONS = {"whip", "slide", "zoom_in", "zoom_out", "spin", "push_up"}
AUTO_MAX_SECONDS = MAX_DURATION
WEEKDAYS_KO = ["월", "화", "수", "목", "금", "토", "일"]
TIME_OF_DAY = [  # (start hour, ko, en)
    (0, "새벽", "Late night"), (5, "아침", "Morning"), (10, "오전", "Late morning"), (12, "점심", "Lunch"),
    (14, "오후", "Afternoon"), (17, "저녁", "Evening"), (20, "밤", "Night"),
]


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
    montage: bool = False          # beat-flash photo in a "photo dump" run
    timelapse: bool = False
    collage: list = field(default_factory=list)   # extra MediaItems shown with this one as a split screen

    @property
    def kind(self) -> str:
        return "collage" if self.collage else self.item.kind


@dataclass
class Chapter:
    shots: list
    title: str = ""
    sub: str = ""
    display: bool = True           # False: a music block only (no card / no title)
    index: int = 0
    bumper: bool = False
    bumper_shot: Shot | None = None
    ts: datetime | None = None
    folder: str = ""
    song: int = 0

    @property
    def seconds(self) -> float:
        return sum(s.desired for s in self.shots)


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


@dataclass
class Hints:
    """Structure hints learned from top YouTube videos (see youtube/profile.py). None = no opinion."""
    chapter_seconds: float | None = None       # typical chapter length
    song_seconds: float | None = None          # how often the background music changes
    chapter_naming: str | None = None          # day | day_ko | time | numbered | place
    hook: bool | None = None                   # cold opens are common
    max_duration: float | None = None          # a comfortable upper length for auto mode
    emoji_rate: float | None = None            # share of top titles that use emojis


class Director:
    def __init__(self, items: list[MediaItem], style: Style, settings, plan: Plan, rng: np.random.Generator,
                 width: int, height: int, hints: Hints | None = None):
        self.items = items
        self.style = style
        self.settings = settings
        self.plan = plan
        self.rng = rng
        self.W, self.H = width, height
        self.aspect = width / height
        self.hints = hints or Hints()
        self.lang = "ko" if str(getattr(settings, "lang", "ko")).startswith("ko") else "en"
        self.win_mult = 1.0
        self._score = {i.id: self._focus_score(i) for i in items}
        self.notes: list[str] = []

    # ------------------------------------------------------------------ scoring
    def _focus_score(self, item: MediaItem) -> float:
        s = item.score
        focus = getattr(self.settings, "focus", "auto")
        if focus == "people":
            s += 0.15 if item.faces else -0.08
        elif focus == "scenery":
            s += (0.12 if any(t in item.tags for t in ("nature", "sky", "night", "bright")) else 0.0)
            s -= 0.1 if len(item.faces) >= 1 and "portrait" in item.tags else 0.0
        return float(s)

    def score(self, item: MediaItem) -> float:
        return self._score.get(item.id, item.score)

    # ------------------------------------------------------------------ shots
    def make_shots(self) -> list[Shot]:
        st = self.style
        shots: list[Shot] = []
        group = 0
        want_speech = self.settings.captions in ("auto", "speech") or True
        for item in self.ordered_items():
            sc = self.score(item)
            if item.kind == "image":
                d = st.avg_shot * (0.85 + 0.35 * sc) * float(self.rng.uniform(0.9, 1.1))
                shots.append(Shot(item, desired=d, score=sc))
                continue
            if item.speech and item.speech_ratio >= 0.2 and want_speech:
                for (a, b, words) in self._speech_chunks(item):
                    shots.append(Shot(item, a, b, desired=b - a, fixed=True, speech=True, words=words,
                                      score=sc + 0.2, group=group))
                group += 1
                continue
            base = st.avg_shot * st.video_mult * (0.9 + 0.4 * sc)
            speed = 1.0
            if st.slow_motion and item.fps >= 48 and item.motion > 0.008:
                speed = 0.5
            src_len = base * speed
            n_seg = int(np.clip(round(item.duration / max(1.0, src_len * 3.5) * self.win_mult), 1,
                                max(3, int(3 * self.win_mult))))
            tl_shot = None
            if st.timelapse and item.duration >= 25 and item.speech_ratio < 0.1 and item.motion > 0.003:
                tl_shot = self._timelapse_shot(item, sc)
            avoid = [(tl_shot.src_start, tl_shot.src_end)] if tl_shot else None
            windows = best_windows(item, min(item.duration, src_len + 0.6), n_seg, avoid)
            windows = self._diverse(item, windows)
            entries = [(a, Shot(item, a, b, desired=min(base, (b - a) / speed), speed=speed, score=sc))
                       for (a, b) in windows]
            if tl_shot:
                entries.append((tl_shot.src_start, tl_shot))
            shots += [s for _, s in sorted(entries, key=lambda e: e[0])]
        return shots

    def _timelapse_shot(self, item: MediaItem, sc: float) -> Shot:
        src = float(min(item.duration * 0.6, 30.0))
        out = float(np.clip(src / 7.0, 2.2, 3.4))
        speed = src / out
        # the steadiest long stretch: the lowest-variance run of samples
        times = np.array(item.sample_times or [0.0])
        start = 0.0
        if len(times) > 4:
            best, start = 1e9, 0.0
            for s0 in np.arange(0.0, max(0.0, item.duration - src) + 1e-6, 1.0):
                m = (times >= s0) & (times < s0 + src)
                if m.sum() < 2:
                    continue
                v = float(np.std(np.array(item.sample_scores)[m]))
                if v < best:
                    best, start = v, float(s0)
        return Shot(item, start, start + src, desired=out, speed=speed, score=sc * 0.9, timelapse=True)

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
        if (intro is not None and intro.kind == "image" and len(items) >= 6 and self._intro_on()
                and self.style.intro != "montage"):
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

    def _intro_on(self) -> bool:
        return bool(self.settings.intro) and getattr(self.settings, "intro_style", "auto") != "none"

    # ------------------------------------------------------------------ photo groups
    def _off_aspect(self, item: MediaItem) -> bool:
        r = (item.width / max(1, item.height)) / self.aspect
        return r < 0.72 or r > 1.45

    def group_photos(self, shots: list[Shot]) -> list[Shot]:
        """Runs of off-aspect photos -> split-screen collages; runs of similar photos -> beat montages."""
        st = self.style
        out: list[Shot] = []
        i = 0
        n = len(shots)
        wide = self.aspect >= 1.2
        while i < n:
            s = shots[i]
            if s.kind != "image":
                out.append(s)
                i += 1
                continue
            # collage: 2-3 consecutive photos that do not fit the frame (portrait photos in 16:9)
            if st.collage > 0 and self._off_aspect(s.item):
                run = [s]
                j = i + 1
                max_n = 3 if (wide or self.aspect <= 0.8) else 2
                while j < n and len(run) < max_n and shots[j].kind == "image" and self._off_aspect(shots[j].item):
                    run.append(shots[j])
                    j += 1
                if len(run) >= 2 and self.rng.random() < st.collage:
                    if len(run) == 3 and not (wide or self.aspect <= 0.8):
                        run = run[:2]
                    shot = Shot(run[0].item, desired=max(2.6, st.avg_shot * 1.35),
                                score=max(x.score for x in run), collage=[x.item for x in run[1:]])
                    out.append(shot)
                    i += len(run)
                    continue
            # montage: 4+ photos taken close together (a burst of moments at one place)
            if st.montage > 0:
                run = [s]
                j = i + 1
                while j < n and shots[j].kind == "image" and not self._off_aspect(shots[j].item):
                    a, b = run[-1].item.timestamp, shots[j].item.timestamp
                    if a and b and abs((b - a).total_seconds()) > 30 * 60:
                        break
                    run.append(shots[j])
                    j += 1
                if len(run) >= 4 and self.rng.random() < st.montage:
                    run = run[:10]
                    for x in run:
                        x.montage = True
                        x.desired = 0.5
                    out += run
                    i += len(run)
                    continue
            out.append(s)
            i += 1
        return out

    # ------------------------------------------------------------------ chapters
    def _folder_of(self, item: MediaItem) -> str:
        try:
            p = Path(item.path).parent
            roots = [r for r in (Path(x).expanduser().resolve() for x in (self.settings.inputs or [])) if r.is_dir()]
            rp = p.resolve()
            for r in roots:
                if rp != r and r in rp.parents:
                    return rp.relative_to(r).parts[0]
                if rp == r and len(roots) >= 2:      # several folders picked one by one: each is a chapter
                    return r.name
        except (OSError, ValueError):
            pass
        return ""

    def chapterize(self, shots: list[Shot], est_total: float) -> list[Chapter]:
        s = self.settings
        mode = getattr(s, "chapters", "auto") or "auto"
        if (mode == "off" or not shots or (self.style.max_duration and self.style.max_duration < 90)
                or (mode == "auto" and est_total < 70) or s.order == "shuffle"):
            return [Chapter(shots, display=False)]
        folders = [self._folder_of(x.item) for x in shots]
        dates = [x.item.timestamp.date() if x.item.timestamp and x.item.ts_source != "mtime" else None for x in shots]
        n_dates = len({d for d in dates if d})
        n_folders = len({f for f in folders if f})
        if mode == "auto":
            if n_folders >= 2 and all(folders):
                mode = "folder"
            elif 2 <= n_dates <= 14:
                mode = "day"
            else:
                mode = "time"
        bounds: list[int] = []
        if mode == "folder":
            # each folder is one chapter: keep its shots together (folders in order of first appearance)
            first = {}
            for k, f in enumerate(folders):
                first.setdefault(f, k)
            order = sorted(range(len(shots)), key=lambda k: (first[folders[k]], k))
            shots[:] = [shots[k] for k in order]
            folders = [folders[k] for k in order]
            bounds = [i for i in range(1, len(shots)) if folders[i] != folders[i - 1]]
        elif mode == "day":
            last = None
            for i, d in enumerate(dates):
                if d is None:
                    continue
                if last is not None and d != last:
                    bounds.append(i)
                last = d
            if not bounds:
                mode = "time"
        if mode in ("time", "scene"):
            chapter_len = self.hints.chapter_seconds or (45.0 if est_total < 180 else 70.0 if est_total < 360 else 90.0)
            chapter_len = float(np.clip(chapter_len, 30.0, 150.0))
            k_target = int(np.clip(round(est_total / chapter_len), 1, 8))
            cands = []
            for i in range(1, len(shots)):
                a, b = shots[i - 1].item, shots[i].item
                if a.id == b.id:
                    continue
                weak = a.ts_source == "mtime" or b.ts_source == "mtime"
                gap = (b.timestamp - a.timestamp).total_seconds() / 60 if a.timestamp and b.timestamp and not weak else 0.0
                vis = float(np.abs(np.array(a.mean_rgb) - np.array(b.mean_rgb)).sum()) * 2.0
                vis += 0.3 * len(set(a.tags) ^ set(b.tags)) / 3
                if mode == "time":
                    if gap < 12:
                        continue
                    score = math.log1p(max(0.0, gap)) + 0.6 * vis
                else:
                    score = vis + 0.4 * math.log1p(max(0.0, gap))
                    if score < 0.5:
                        continue
                cands.append((score, i))
            cands.sort(reverse=True)
            min_len = max(3, int(len(shots) * 0.1))
            for score, i in cands:
                if len(bounds) >= k_target - 1:
                    break
                edges = sorted(bounds + [i])
                sizes = np.diff([0] + edges + [len(shots)])
                if sizes.min() >= min_len:
                    bounds = edges
        bounds = sorted(set(bounds))
        if not bounds:
            return [Chapter(shots, display=False)]
        chapters = []
        prev = 0
        for b in bounds + [len(shots)]:
            chapters.append(Chapter(shots[prev:b]))
            prev = b
        # merge chapters that are too thin to deserve a card
        merged: list[Chapter] = []
        for ch in chapters:
            if merged and (len(ch.shots) < 2 or ch.seconds < 6.0):
                merged[-1].shots += ch.shots
            else:
                merged.append(ch)
        if len(merged) >= 2 and (len(merged[0].shots) < 2 or merged[0].seconds < 6.0):
            merged[1].shots = merged[0].shots + merged[1].shots
            merged.pop(0)
        if len(merged) < 2:
            return [Chapter(shots, display=False)]
        for k, ch in enumerate(merged):
            ch.index = k + 1
            ch.ts = next((x.item.timestamp for x in ch.shots if x.item.timestamp), None)
            ch.folder = self._folder_of(ch.shots[0].item)
        self._name_chapters(merged, mode)
        self.notes.append(f"챕터 {len(merged)}개 ({ {'day': '날짜별', 'time': '시간대별', 'scene': '장면별', 'folder': '폴더별'}.get(mode, mode)})")
        return merged

    def _name_chapters(self, chapters: list[Chapter], mode: str):
        ko = self.lang == "ko"
        names = [str(n).strip() for n in (getattr(self.settings, "chapter_names", None) or []) if str(n).strip()]
        naming = self.hints.chapter_naming or ""
        labels = []
        for ch in chapters:
            ts = ch.ts
            if mode == "day":
                title = (f"{ch.index}일차" if naming == "day_ko" else f"DAY {ch.index}")
                sub = (f"{ts.month}월 {ts.day}일 ({WEEKDAYS_KO[ts.weekday()]})" if ko else ts.strftime("%b %d, %a")) if ts else ""
            elif mode == "time" and ts:
                lab = next((ko_ if ko else en for h, ko_, en in reversed(TIME_OF_DAY) if ts.hour >= h), "")
                title = lab
                hour = ts.hour % 12 or 12
                sub = (f"{'오전' if ts.hour < 12 else '오후'} {hour}:{ts.minute:02d}" if ko
                       else ts.strftime("%I:%M %p").lstrip("0"))
            elif mode == "folder" and ch.folder:
                # drop sort prefixes like "01_" or "2. " but keep meaningful numbers ("1일차 공항")
                title = re.sub(r"^(?:\d{1,3}\s*[._\-)]\s*)+", "", ch.folder).replace("_", " ").strip() or ch.folder
                sub = (f"{ts.month}월 {ts.day}일" if ko else ts.strftime("%b %d")) if ts else ""
            else:
                title = f"PART {ch.index}"
                sub = (f"{ts.month}월 {ts.day}일" if ko else ts.strftime("%b %d")) if ts else ""
            labels.append([title, sub])
        # duplicate time-of-day labels ("오후", "오후") -> add the hour
        if mode == "time":
            seen: dict = {}
            for lab in labels:
                seen[lab[0]] = seen.get(lab[0], 0) + 1
            for lab, ch in zip(labels, chapters):
                if seen.get(lab[0], 0) > 1 and ch.ts:
                    h = ch.ts.hour % 12 or 12
                    lab[0] = f"{lab[0]} {h}시" if ko else f"{lab[0]} {h}{'am' if ch.ts.hour < 12 else 'pm'}"
        # AI (Claude) names, then the user's own names win
        for lab, ch in zip(labels, chapters):
            for x in ch.shots[:3]:
                ai = self.plan.chapters.get(x.item.id)
                if ai and mode not in ("day",):
                    lab[0] = ai[0] or lab[0]
                    lab[1] = ai[1] or lab[1]
                    break
                if ai and mode == "day" and ai[1]:
                    lab[1] = ai[1]
                    break
        for k, lab in enumerate(labels):
            if k < len(names):
                lab[0] = names[k]
        if naming == "numbered" and mode != "day" and not names:
            for k, lab in enumerate(labels):
                lab[0] = f"{k + 1}. {lab[0]}" if not lab[0].startswith("PART") else lab[0]
        for lab, ch in zip(labels, chapters):
            ch.title, ch.sub = lab[0][:24], lab[1][:32]

    def _split_for_music(self, chapters: list[Chapter], song_len: float) -> list[Chapter]:
        """Split very long chapters into music blocks (no visible chapter card) so songs can change."""
        out = []
        for ch in chapters:
            if ch.seconds <= song_len * 1.7 or len(ch.shots) < 6:
                out.append(ch)
                continue
            parts = int(math.ceil(ch.seconds / song_len))
            per = ch.seconds / parts
            acc, cur, first = 0.0, [], True
            for sh in ch.shots:
                cur.append(sh)
                acc += sh.desired
                if acc >= per and len(cur) >= 3 and len(out) < 40:
                    out.append(self._part_of(ch, cur, first))
                    cur, acc, first = [], 0.0, False
            if cur:
                if len(cur) < 3 and out and out[-1].index == ch.index:
                    out[-1].shots += cur
                else:
                    out.append(self._part_of(ch, cur, first))
        return out

    @staticmethod
    def _part_of(ch: Chapter, shots: list, first: bool) -> Chapter:
        return Chapter(shots, ch.title, ch.sub, display=ch.display and first, index=ch.index, ts=ch.ts,
                       folder=ch.folder, bumper=ch.bumper and first, bumper_shot=ch.bumper_shot if first else None)

    # ------------------------------------------------------------------ duration budget
    def target_duration(self, natural: float) -> float | None:
        target = self.settings.duration
        cap = AUTO_MAX_SECONDS
        if self.hints.max_duration:
            cap = min(cap, max(90.0, self.hints.max_duration))
        if not target and natural > cap:
            target = cap
            log.info("자동 길이 제한: 가장 좋은 장면 위주로 약 %d분 분량으로 편집합니다", int(cap // 60))
        if self.style.max_duration:
            target = min(target or self.style.max_duration, self.style.max_duration)
        if target:
            target = min(float(target), AUTO_MAX_SECONDS)
        return target

    def budget(self, chapters: list[Chapter], body_target: float | None) -> None:
        """Fit the chapters' shots to a body duration (drop weakest shots, keep every chapter alive, rescale)."""
        if not body_target:
            return
        shots = [s for ch in chapters for s in ch.shots]
        total = sum(s.desired for s in shots)
        if total > body_target * 1.12:
            per_ch = {id(ch): len(ch.shots) for ch in chapters}
            owner = {id(s): ch for ch in chapters for s in ch.shots}
            order = sorted([s for s in shots if not s.fixed], key=lambda s: s.score + (0.3 if s.collage else 0))
            drop = set()
            for s in order:
                if total <= body_target * 1.08:
                    break
                ch = owner[id(s)]
                if per_ch[id(ch)] <= 2:
                    continue
                drop.add(id(s))
                per_ch[id(ch)] -= 1
                total -= s.desired
            for ch in chapters:
                ch.shots = [s for s in ch.shots if id(s) not in drop]
            # speech alone may still exceed the target: trim trailing speech chunks of the longest chapter
            while sum(ch.seconds for ch in chapters) > body_target * 1.3:
                ch = max(chapters, key=lambda c: c.seconds)
                if len(ch.shots) <= 1:
                    break
                ch.shots.pop()
        shots = [s for ch in chapters for s in ch.shots]
        total = sum(s.desired for s in shots)
        var = sum(s.desired for s in shots if not s.fixed and not s.montage and not s.timelapse)
        fixed = total - var
        if var > 0:
            scale = float(np.clip((body_target - fixed) / var, 0.55, getattr(self, "max_stretch", 1.8)))
            for s in shots:
                if not s.fixed and not s.montage and not s.timelapse:
                    s.desired *= scale
        if sum(s.desired for s in shots) < body_target * 0.8 and self.settings.duration:
            self.notes.append(f"사진·영상 분량이 부족해 요청보다 짧게 만들었습니다 "
                              f"(약 {int(sum(s.desired for s in shots) // 60)}분 {int(sum(s.desired for s in shots) % 60)}초)")

    # ------------------------------------------------------------------ main
    def build(self, music_factory) -> tuple[Timeline, MusicResult | None]:
        st = self.style
        s = self.settings
        shots = self.make_shots()
        if not shots:
            raise ValueError("사용할 수 있는 사진/영상이 없습니다.")
        natural = sum(x.desired for x in shots)
        target = self.target_duration(natural + 8)
        if target and target > natural * 1.3 and any(i.kind == "video" for i in self.items):
            # a longer video was requested: take more moments from the footage
            self.win_mult = float(min(5.0, target / max(1.0, natural)))
            shots = self.make_shots()
        natural = sum(x.desired for x in shots)
        if target and natural < target * 0.95:
            # not much material for the requested length: no beat-flash montages, hold shots longer
            self.style.montage = 0.0
            self.max_stretch = 2.3
        shots = self.group_photos(shots)
        est_total = target or sum(x.desired for x in shots)
        chapters = self.chapterize(shots, est_total)

        # ---- structure
        bpm0 = music_factory.bpm_hint()
        bar0 = 240.0 / bpm0
        intro_on = self._intro_on() and st.intro != "shorts"
        hook_pref = getattr(s, "hook", "auto")
        want_hook = (hook_pref == "on" or (hook_pref == "auto" and (st.hook or bool(self.hints.hook and st.name != "memories"))))
        want_hook = want_hook and self._intro_on() and len([x for x in shots if not x.speech]) >= 5
        teaser = self._pick_teaser(shots) if want_hook and st.intro not in ("shorts",) else None
        if intro_on and st.intro == "montage" and teaser is None:
            want_hook = False            # the intro itself is the montage
        hook_bars = max(1, int(round(3.4 / bar0))) if (want_hook and teaser is None) else 0
        intro_len = {"montage": 5.0, "minimal": 3.6, "handwriting": 3.8, "magazine": 3.4, "split": 3.4,
                     "film": 3.6, "camcorder": 3.4}.get(st.intro, 2.9)
        intro_bars = max(1, int(math.ceil(intro_len / bar0))) if intro_on else 0
        endscreen = float(getattr(s, "endscreen", 0.0) or 0.0)
        outro_bars = max(1, int(round((3.2 + endscreen) / bar0))) if s.outro else 1
        card = st.chapter_style in CHAPTER_CARD_STYLES
        display_chapters = [c for c in chapters if c.display]
        for c in display_chapters:
            c.bumper = card
        n_bumpers = sum(1 for c in chapters if c.bumper)
        fixed_seconds = (hook_bars + intro_bars + outro_bars) * bar0 + n_bumpers * max(bar0, 1.8) + music_factory.tail
        fixed_seconds += teaser.desired if teaser else 0.0
        self.budget(chapters, (target - fixed_seconds) if target else None)
        chapters = [c for c in chapters if c.shots]
        for c in chapters:
            if c.bumper:
                self._pick_bumper_shot(c)

        # ---- songs: a new song every ~song_len seconds, switching on chapter boundaries
        song_len = float(np.clip(self.hints.song_seconds or 100.0, 60.0, 200.0))
        multi = (music_factory.mode == "generate" and getattr(s, "music_change", "auto") != "single"
                 and sum(c.seconds for c in chapters) > song_len * 1.5)
        if multi and getattr(s, "music_change", "auto") != "chapter":
            chapters = self._split_for_music(chapters, song_len)
        songs = self._group_songs(chapters, song_len, multi, getattr(s, "music_change", "auto") == "chapter")
        plan = music_factory.song_plan(len(songs))
        specs = []
        segs = []      # (kind, bars, chapter)
        for k, (members, (genre, bpm)) in enumerate(zip(songs, plan)):
            bar = 240.0 / bpm
            song_segs = []
            if k == 0 and hook_bars:
                song_segs.append(("hook", max(1, int(round(3.4 / bar))), None))
            if k == 0 and intro_bars:
                song_segs.append(("intro", max(1, int(math.ceil(intro_len / bar))), None))
            for ch in members:
                ch.song = k
                if ch.bumper:
                    song_segs.append(("bumper", max(1, int(round(2.2 / bar))), ch))
                body = ch.seconds
                song_segs.append(("body", max(1, int(round(body / bar))), ch))
            if k == len(songs) - 1:
                song_segs.append(("outro", max(1, int(round((3.2 + endscreen) / bar))) if s.outro else 1, None))
            total_bars = sum(b for _, b, _ in song_segs)
            hook_b = sum(b for kind, b, _ in song_segs if kind == "hook")
            first_real = next((x for x in song_segs if x[0] not in ("hook",)), None)
            intro_b = first_real[1] if first_real and first_real[0] in ("intro", "bumper") else (1 if k > 0 else 0)
            outro_b = song_segs[-1][1] if song_segs[-1][0] == "outro" else 1
            body_b = total_bars - hook_b - intro_b - outro_b
            while body_b < 1:           # a tiny block: lengthen its last body segment by a bar
                idx = max(i for i, x in enumerate(song_segs) if x[0] == "body")
                song_segs[idx] = ("body", song_segs[idx][1] + 1, song_segs[idx][2])
                body_b += 1
            specs.append(dict(genre=genre, bpm=bpm, hook=hook_b, intro=intro_b, body=body_b, outro=outro_b))
            segs += song_segs
        grid_music, music = music_factory.render(specs)
        pre = teaser.desired if teaser else 0.0
        grid = MusicGrid.from_result(grid_music, bpm0, sum(b for _, b, _ in segs), music_factory.tail)
        if pre:
            grid = grid.shifted(pre)
        total = grid.duration
        tl = Timeline(self.W, self.H, s.fps, total, style=st.name)
        tl.music_offset = pre
        tl.grade = st.grade.__dict__.copy()
        tl.beats = [float(b) for b in grid.beats]
        self._clip_id = 0
        self._used_hook = set()

        # ---- segment times from the global bar grid
        times = []
        bar_idx = 0
        for kind, bars, ch in segs:
            t0 = grid.bar_time(bar_idx)
            bar_idx += bars
            t1 = grid.bar_time(bar_idx)
            times.append((kind, t0, t1, ch))
        h_end = next((t1 for kind, t0, t1, _ in times if kind == "hook"), pre)
        i_span = next(((t0, t1) for kind, t0, t1, _ in times if kind == "intro"), None)
        i_end = i_span[1] if i_span else h_end
        b_end = next((t0 for kind, t0, t1, _ in times if kind == "outro"), total)
        tl.body_range = (i_end, b_end)

        # ---- cold open
        if teaser:
            self._layout_teaser(tl, teaser, 0.0, pre)
        if hook_bars:
            hk = next((t0, t1) for kind, t0, t1, _ in times if kind == "hook")
            self._layout_hook(tl, shots, hk[0], hk[1], grid)
        # ---- intro
        intro_clip = None
        if i_span:
            if st.intro == "montage":
                intro_clip = self._intro_montage(tl, shots, i_span[0], i_span[1], grid)
            else:
                intro_clip = self._intro_clip(tl, shots, i_span[0], i_span[1])
        # ---- chapters
        body_clips: list[Clip] = []
        bumpers: list[tuple[Clip, Chapter]] = []
        chapter_starts: list[tuple[float, Chapter, Clip | None]] = []
        for kind, t0, t1, ch in times:
            if kind == "bumper":
                clip = self._bumper_clip(tl, ch, t0, t1)
                bumpers.append((clip, ch))
                chapter_starts.append((t0, ch, clip))
            elif kind == "body":
                clips = self._layout_body(tl, ch.shots, t0, t1, grid, ch)
                if ch.display and not ch.bumper and clips:
                    chapter_starts.append((t0, ch, clips[0]))
                body_clips += clips
        # ---- outro: the last body shot keeps going, blurs and darkens under the end card
        if body_clips:
            last = body_clips[-1]
            last.effects["orig_end"] = last.body_end
            unsuitable = (last.effects.get("timelapse") or last.effects.get("montage") or last.speech
                          or last.kind == "collage")
            if unsuitable and total - b_end > 1.0:
                last = self._outro_clip(tl, b_end, total, shots)
                body_clips.append(last)
            last.end = total
            last.body_end = total
            last.effects["outro_from"] = b_end
            last.motion = self._motion_for(last, total - last.start, last_index=True)
        # ---- transitions between consecutive clips
        seq = sorted(tl.clips, key=lambda c: c.body_start)
        self._make_transitions(tl, seq, grid, intro_clip)
        # ---- text layers
        self._texts(tl, body_clips, h_end, i_end, b_end, total, intro_clip, chapter_starts, endscreen)
        # ---- beat bumps and sfx
        self._bumps(tl, grid, body_clips)
        self._sfx(tl, h_end, i_end, bumpers)
        self._audio_cuts(tl)
        tl.fade_out = min(1.2, music_factory.tail * 0.5 + 0.2)
        # cinematic/typewriter intros rise from black; "soft" fades up from white inside its title template
        tl.fade_in = 0.6 if st.intro in ("cinematic", "typewriter", "film") and intro_bars and not pre else 0.0
        tl.meta = {"title": self.plan.title, "subtitle": self.plan.subtitle, "bpm": grid.bpm,
                   "sections": [(x.name, round(x.start, 2), round(x.end, 2)) for x in grid.sections],
                   "music": getattr(music, "genre", "none") if music is not None else "none",
                   "songs": [{"genre": sp["genre"], "bpm": sp["bpm"]} for sp in specs] if music is not None else [],
                   "key": getattr(music, "key", "") if music is not None else "",
                   "chapters": len(display_chapters), "notes": list(self.notes)}
        return tl, music

    def _group_songs(self, chapters: list[Chapter], song_len: float, multi: bool, per_chapter: bool):
        if not multi or len(chapters) == 1:
            return [chapters]
        songs, cur, acc = [], [], 0.0
        for ch in chapters:
            d = ch.seconds + (2.2 if ch.bumper else 0.0)
            if cur and (per_chapter and ch.display or (acc + d > song_len * 1.35 and acc >= song_len * 0.6)):
                songs.append(cur)
                cur, acc = [], 0.0
            cur.append(ch)
            acc += d
        if cur:
            if songs and acc < song_len * 0.35:
                songs[-1] += cur
            else:
                songs.append(cur)
        return songs

    # ------------------------------------------------------------------ layout helpers
    def _new_clip(self, shot: Shot, start: float, end: float, role: str) -> Clip:
        item = shot.item
        kind = "collage" if shot.collage else item.kind
        clip = Clip(id=self._clip_id, item_id=item.id, kind=kind, path=item.path, start=start, end=end,
                    src_start=shot.src_start, speed=shot.speed, focus=tuple(item.focus), subject=tuple(item.subject),
                    src_size=(item.width, item.height), role=role, speech=shot.speech, body_start=start,
                    body_end=end)
        self._clip_id += 1
        clip.fit = self._fit_mode(item)
        clip.grade = {"luma": item.luma_median, "mean_rgb": list(item.mean_rgb)}
        if shot.collage:
            members = [item] + list(shot.collage)
            step = min(0.22, max(0.1, (end - start) * 0.08))
            clip.cells = [{"path": m.path, "focus": tuple(m.focus), "subject": tuple(m.subject),
                           "src_size": (m.width, m.height), "grade": {"luma": m.luma_median, "mean_rgb": list(m.mean_rgb)},
                           "delay": k * step, "item_id": m.id} for k, m in enumerate(members)]
            light = self.style.look in ("pastel", "film", "fuji") or self.style.name in ("daily", "routine")
            clip.effects["collage_bg"] = (244, 240, 232) if light else (14, 14, 16)
        if item.kind == "video" and item.has_audio and not shot.collage:
            if shot.speech:
                clip.audio_gain = 1.0
            elif self.settings.original_audio is not None:
                clip.audio_gain = self.settings.original_audio
            else:
                clip.audio_gain = 0.28 if self.settings.music != "none" else 0.9
        if shot.timelapse:
            clip.audio_gain = 0.0
            clip.effects["timelapse"] = round(shot.speed)
        clip.motion = self._motion_for(clip, end - start)
        if shot.montage:
            z = 1.04 + 0.03 * float(self.rng.random())
            clip.motion = Motion("static", z, z, clip.focus[0], clip.focus[1], clip.focus[0], clip.focus[1], punch=0.06,
                                 punch_time=0.18)
            clip.effects["montage"] = True
        if self.style.handheld > 0 and kind != "collage":
            m = clip.motion
            amp = 0.0045 * self.style.handheld
            m.shake = amp
            m.z0, m.z1 = max(m.z0, 1.0 + amp * 5), max(m.z1, 1.0 + amp * 5)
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
        if clip.kind == "collage":
            return Motion("static", 1.0, 1.0)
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

    def _pick_teaser(self, shots: list[Shot]) -> Shot | None:
        """A short, lively spoken line from later in the video for a natural-sound cold open."""
        cands = []
        n = len(shots)
        for k, s in enumerate(shots):
            if not s.speech or s.collage:
                continue
            d = s.src_end - s.src_start
            if not 1.2 <= d <= 5.0:
                continue
            words = " ".join(w.get("word", "") if isinstance(w, dict) else str(w) for w in s.words)
            lively = 0.25 if re.search(r"[!?]|대박|와|헐|진짜|미쳤|wow|omg", words, re.I) else 0.0
            later = 0.15 if k > n * 0.3 else 0.0
            cands.append((s.score + lively + later - abs(d - 2.8) * 0.05, s))
        if not cands:
            return None
        best = max(cands, key=lambda c: c[0])[1]
        return Shot(best.item, best.src_start, best.src_end, desired=best.src_end - best.src_start, fixed=True,
                    speech=True, words=best.words, score=best.score, role="hook", group=-2)

    def _layout_teaser(self, tl: Timeline, teaser: Shot, t0: float, t1: float):
        clip = self._new_clip(teaser, t0, t1, "hook")
        clip.audio_gain = 1.0
        clip.effects["teaser"] = True
        clip.motion = Motion("static", 1.06, 1.06, clip.focus[0], clip.focus[1], clip.focus[0], clip.focus[1])
        tl.clips.append(clip)
        self._used_hook.add(teaser.item.id)

    def _layout_hook(self, tl: Timeline, shots: list[Shot], t0: float, t1: float, grid: "MusicGrid"):
        # the strongest moments from across the whole video, not just the start
        cands = sorted([s for s in shots if not s.speech and not s.collage], key=lambda s: -s.score)
        picked: list[Shot] = []
        used = set()
        for s in cands:
            if s.item.id in used:
                continue
            picked.append(s)
            used.add(s.item.id)
            if len(picked) >= 4:
                break
        picked.sort(key=lambda s: shots.index(s) if s in shots else 0)
        self._place_quick(tl, picked, t0, t1, grid, "hook", punch=0.14)
        self._used_hook |= used

    def _place_quick(self, tl, picked, t0, t1, grid, role, punch=0.1, per_beats=None) -> list[Clip]:
        beats = [b for b in grid.beats if t0 - 1e-6 <= b <= t1 + 1e-6]
        n = len(picked)
        if n == 0:
            return []
        per = per_beats or max(1, (len(beats) - 1) // n)
        times = [beats[min(k * per, len(beats) - 1)] for k in range(n)] + [t1]
        clips = []
        for k, s in enumerate(picked):
            if times[k + 1] - times[k] < 0.15:
                continue
            hs = Shot(s.item, s.src_start, s.src_end, desired=times[k + 1] - times[k], speed=1.0, score=s.score)
            if s.kind == "video":
                hs.src_start = max(0.0, s.item.best_time - 0.3)
            clip = self._new_clip(hs, times[k], times[k + 1], role)
            clip.motion.punch = punch
            clip.audio_gain = 0.0
            tl.clips.append(clip)
            clips.append(clip)
        return clips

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
                return (self.score(i) + (0.12 if fit == "cover" else -0.25 if fit == "blur" else 0.0)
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
                             0.5 + (clip.focus[1] - 0.5) * 0.3, ease="out_cubic" if tpl == "impact" else "smooth",
                             shake=clip.motion.shake)
        clip.effects["darken"] = {"impact": 0.45, "cinematic": 0.4, "pop": 0.22, "soft": 0.3, "typewriter": 0.38,
                                  "minimal": 0.18, "handwriting": 0.3, "magazine": 0.28, "split": 0.25, "film": 0.3,
                                  "camcorder": 0.12}.get(tpl, 0.3)
        clip.effects["blur"] = {"impact": 0.35, "soft": 0.25, "typewriter": 0.5, "handwriting": 0.2}.get(tpl, 0.0)
        tl.clips.append(clip)
        return clip

    def _intro_montage(self, tl: Timeline, shots: list[Shot], t0: float, t1: float, grid: "MusicGrid") -> Clip:
        """Photo-dump intro: quick beat cuts of the best moments, then the title lands on the last shot."""
        beats = [b for b in grid.beats if t0 - 1e-6 <= b <= t1 + 1e-6]
        reveal_at = t0 + (t1 - t0) * 0.5
        cut_end = min(beats, key=lambda b: abs(b - reveal_at)) if beats else reveal_at
        cands = sorted([s for s in shots if not s.speech and not s.collage and s.item.id not in self._used_hook],
                       key=lambda s: -s.score)
        n_beats = max(1, len([b for b in beats if b < cut_end - 1e-6]))
        want = int(np.clip(n_beats, 3, 8))
        picked, used = [], set()
        for s in cands:
            if s.item.id in used:
                continue
            picked.append(s)
            used.add(s.item.id)
            if len(picked) >= want:
                break
        picked.sort(key=lambda s: (s.item.timestamp or datetime.min))
        per = max(1, n_beats // max(1, len(picked)))
        self._place_quick(tl, picked, t0, cut_end, grid, "intro", punch=0.08, per_beats=per)
        clip = self._intro_clip(tl, shots, cut_end, t1)
        clip.effects["darken"] = 0.3
        self._montage_reveal = (cut_end - t0) / max(1e-3, t1 - t0)
        return clip

    def _outro_clip(self, tl: Timeline, t0: float, t1: float, shots: list[Shot]) -> Clip:
        """A calm photo (or steady video moment) under the end card when the last shot is a timelapse/montage."""
        cands = [s for s in shots if s.kind == "image" and not s.montage and self._fit_mode(s.item) != "blur"]
        cands = cands or [s for s in shots if s.kind in ("image", "video") and not s.timelapse and not s.speech]
        pick = max(cands, key=lambda s: s.score) if cands else shots[-1]
        shot = Shot(pick.item, max(0.0, pick.item.best_time - 0.5) if pick.kind == "video" else 0.0, desired=t1 - t0)
        clip = self._new_clip(shot, t0, t1, "body")
        clip.audio_gain = 0.0
        clip.effects.pop("timelapse", None)
        tl.clips.append(clip)
        return clip

    def _pick_bumper_shot(self, ch: Chapter):
        """The chapter's establishing shot sits under its title card (and is not repeated right after)."""
        cands = [s for s in ch.shots[: max(3, len(ch.shots) // 3)] if not s.speech and not s.montage and not s.collage]
        if not cands:
            cands = [s for s in ch.shots if not s.speech] or ch.shots[:1]
        best = max(cands, key=lambda s: s.score + (0.1 if self._fit_mode(s.item) == "cover" else -0.2))
        ch.bumper_shot = best
        if len(ch.shots) >= 4 and best in ch.shots and not best.fixed:
            ch.shots.remove(best)

    def _bumper_clip(self, tl: Timeline, ch: Chapter, t0: float, t1: float) -> Clip:
        s = ch.bumper_shot or ch.shots[0]
        shot = Shot(s.item, s.src_start, s.src_end, desired=t1 - t0, speed=1.0 if s.timelapse else s.speed,
                    score=s.score, collage=list(s.collage))
        clip = self._new_clip(shot, t0, t1, "bumper")
        clip.audio_gain = 0.0
        clip.chapter = ch.index
        tpl = self.style.chapter_style
        if clip.kind != "collage":
            clip.motion = Motion("zoom_in", 1.02, 1.08, 0.5, 0.5, clip.focus[0], clip.focus[1], shake=clip.motion.shake)
        clip.effects["darken"] = {"card": 0.4, "number": 0.45, "film": 0.35, "bold": 0.2}.get(tpl, 0.35)
        clip.effects["blur"] = {"card": 0.25, "number": 0.15}.get(tpl, 0.0)
        tl.clips.append(clip)
        return clip

    def _layout_body(self, tl: Timeline, shots: list[Shot], t0: float, t1: float, grid: "MusicGrid",
                     chapter: Chapter | None = None) -> list[Clip]:
        st = self.style
        n = len(shots)
        span = t1 - t0
        beats = [b for b in grid.beats if t0 - 1e-6 <= b <= t1 + 1e-6]
        beat = float(np.median(np.diff(beats))) if len(beats) >= 3 else 60.0 / grid.bpm
        # energy-weighted desired lengths, normalised to the span
        acc = t0
        weights = []
        for s in shots:
            e = grid.energy_at(acc)
            f = 1.0 + st.energy_contrast * (0.6 - e)
            w = s.desired if (s.fixed or s.montage) else s.desired * f
            if s.montage:
                w = beat
            weights.append(w)
            acc += w
        fixed_total = sum(w for s, w in zip(shots, weights) if s.fixed or s.montage)
        var_total = sum(w for s, w in zip(shots, weights) if not (s.fixed or s.montage))
        scale = max(0.2, (span - fixed_total) / var_total) if var_total > 0 else 1.0
        targets = [w if (s.fixed or s.montage) else w * scale for s, w in zip(shots, weights)]
        if var_total == 0 and fixed_total > 0:
            k = span / max(1e-6, fixed_total)
            targets = [w * k for w in targets]
        downs = set(round(x, 3) for x in grid.downbeats)
        base_min = max(st.min_shot, beat * 0.95)
        clips = []
        cur = t0
        cum_target = t0
        for idx, (s, d) in enumerate(zip(shots, targets)):
            remaining = n - idx - 1
            cum_target += d
            min_len = beat * 0.95 if s.montage else base_min
            min_rest = sum((beat * 0.95 if x.montage else base_min) for x in shots[idx + 1:])
            if remaining == 0:
                end = t1
            else:
                latest = t1 - min_rest
                if s.fixed:
                    # speech: end on the first beat after the sentence (footage permitting)
                    after = [b for b in beats if b >= cur + d - 0.05]
                    end = after[0] if after else cur + d
                    if end - (cur + d) > beat * 0.75:
                        end = cur + d
                elif s.montage:
                    after = [b for b in beats if b >= cur + beat * 0.9]
                    end = after[0] if after else cur + beat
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
            if chapter is not None:
                clip.chapter = chapter.index
            if s.fixed:
                clip.effects["group"] = s.group
            if s.kind == "video" and s.speed == 1.0 and not s.fixed:
                usable = s.item.duration - s.src_start
                if usable < (end - cur):
                    clip.src_start = max(0.0, s.item.duration - (end - cur) - 0.05)
            # punch-in on strong beats (retention trick)
            if (st.punch_in and not s.speech and not s.montage and s.kind != "collage"
                    and self.rng.random() < st.punch_in and round(cur, 3) in downs):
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
        vertical = self.aspect < 0.8
        for a, b in zip(seq, seq[1:]):
            boundary = b.body_start
            if a.role in ("hook", "intro") and b.role == a.role:
                kind = "cut"
            elif a.effects.get("teaser"):
                kind = "dip_black" if b.role != "hook" else "cut"
            elif a.role == "hook":
                kind = "flash" if st.intro != "cinematic" else "dip_black"
            elif a.role == "intro" and b.role == "bumper":
                kind = "crossfade"
            elif b.role == "bumper":
                kind = "cut" if st.chapter_style == "bold" else st.chapter_transition
            elif a.role == "bumper":
                kind = "cut" if st.chapter_style == "bold" else ("crossfade" if st.chapter_style != "film" else "film_burn")
            elif a.role == "intro":
                kind = st.big_transition if st.big_transition != "cut" else "flash"
            elif a.effects.get("montage") or b.effects.get("montage"):
                kind = "cut"
            elif a.speech and b.speech and a.effects.get("group") == b.effects.get("group"):
                kind = "cut"
            elif a.speech or b.speech:
                kind = "crossfade" if "crossfade" in weights and self.rng.random() < 0.4 else "cut"
            elif a.chapter != b.chapter and b.chapter:
                kind = st.big_transition
            elif round(boundary, 3) in section_starts:
                kind = st.big_transition
            else:
                excl = (prev_kind,) if prev_kind and prev_kind != "cut" else ()
                kind = weighted_choice(self.rng, weights, exclude=excl)
            if vertical and kind in ("whip", "slide") and self.rng.random() < 0.5:
                kind = "push_up"
            dur = times.get(kind, 0.5) if kind != "cut" else 0.0
            if a.role == "bumper" and kind == "crossfade":
                dur = 0.4
            if kind != "cut":
                # never eat more than 40% of either shot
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
               intro_clip: Clip | None, chapter_starts, endscreen: float):
        st = self.style
        plan = self.plan
        cap_mode = self.settings.captions
        ko = self.lang == "ko"
        first_ts = min((i.timestamp for i in self.items if i.timestamp), default=None)
        # title
        if intro_clip is not None and plan.title:
            t_start = intro_clip.body_start
            extra = {"ts": first_ts.isoformat() if first_ts else "", "date": first_ts.strftime("%Y.%m.%d") if first_ts else ""}
            if st.intro == "montage":
                t_start = min(c.body_start for c in tl.clips if c.role == "intro")
                extra["reveal"] = getattr(self, "_montage_reveal", 0.5)
            tl.texts.append(TextEvent("title", t_start, intro_clip.body_end, plan.title, plan.subtitle,
                                      template=st.intro, extra=extra))
        elif st.intro == "shorts" and plan.title and self._intro_on():
            tl.texts.append(TextEvent("title", 0.0, min(b_end, max(2.6, h_end + 1.8)), plan.title, plan.subtitle,
                                      template="shorts"))
        hook_clips = [c for c in tl.clips if c.role == "hook" and not c.effects.get("teaser")]
        if hook_clips and plan.hook_text and st.intro != "shorts":
            tl.texts.append(TextEvent("hook", hook_clips[0].body_start + 0.15, h_end - 0.1, plan.hook_text,
                                      template="hook"))
        # speech captions (body + teaser)
        speech_spans = []
        speech_clips = [c for c in tl.clips if c.speech and c.role in ("body", "hook")]
        if cap_mode in ("auto", "speech"):
            for c in sorted(speech_clips, key=lambda c: c.start):
                item = next(i for i in self.items if i.id == c.item_id)
                words = []
                for seg in item.speech:
                    for w in seg.get("words") or [{"start": seg["start"], "end": seg["end"], "word": seg["text"]}]:
                        t0 = c.start + (w["start"] - c.src_start) / c.speed
                        t1 = c.start + (w["end"] - c.src_start) / c.speed
                        if t0 >= c.start - 0.05 and t1 <= c.end + 0.2 and t0 < min(c.end, total - 0.5):
                            words.append((max(t0, c.start), min(t1, c.end), w["word"].strip()))
                if words:
                    speech_spans.append((words[0][0], words[-1][1]))
                for ev in group_words(words, st.caption_for_speech()):
                    tl.texts.append(ev)
        else:
            for c in speech_clips:
                speech_spans.append((c.start, c.end))
        tl.speech_spans = speech_spans
        # chapter titles
        chapter_windows = []
        for t0, ch, clip in chapter_starts:
            if not ch.display or not ch.title:
                continue
            if ch.bumper and clip is not None:
                a, b = clip.body_start, clip.body_end
            else:
                dur = 2.8 if st.chapter_style != "minimal" else 3.2
                a, b = t0 + 0.1, min(t0 + dur, b_end - 0.2)
            if b - a < 0.6:
                continue
            tl.texts.append(TextEvent("chapter", a, b, ch.title, ch.sub, template=st.chapter_style,
                                      extra={"index": ch.index, "ts": ch.ts.isoformat() if ch.ts else ""}))
            tl.chapters.append({"start": round(a if not ch.bumper else clip.start, 2), "title": ch.title,
                                "sub": ch.sub})
            chapter_windows.append((a - 0.5, b + 1.0))
        # story captions
        if cap_mode in ("auto", "story") and st.story_captions != "none":
            gap = 2.6 if total < 150 else 5.0 if total < 360 else 7.0
            last_t = -10.0
            speech_times = [(ev.start, ev.end) for ev in tl.texts if ev.kind == "speech"]
            seen_items = set()
            for idx, c in enumerate(body):
                if c.item_id in seen_items or c.effects.get("montage"):
                    continue
                seen_items.add(c.item_id)
                text = plan.captions.get(c.item_id)
                if not text or c.speech:
                    continue
                start = c.body_start + 0.12
                if start - last_t < gap:
                    continue
                if any(a < start + 2 and b > start for a, b in speech_times + chapter_windows):
                    continue
                nxt = body[idx + 1].body_start if idx + 1 < len(body) else b_end
                end = min(max(nxt, start + 2.2), start + 3.6, b_end - 0.1)
                if end - start < 1.2:
                    continue
                tl.texts.append(TextEvent("story", start, end, text, template=st.name))
                last_t = end
        # camcorder date stamps
        if st.date_stamp:
            by_id = {i.id: i for i in self.items}
            for c in sorted(tl.clips, key=lambda c: c.body_start):
                if c.role in ("intro",) or c.body_end - c.body_start < 0.5:
                    continue
                it = by_id.get(c.item_id)
                if it is None or not it.timestamp:
                    continue
                a, b = c.body_start, min(c.body_end, b_end)
                if b - a < 0.4:
                    continue
                tl.texts.append(TextEvent("stamp", a, b, "", extra={"ts": it.timestamp.isoformat(),
                                                                      "rec": st.look == "camcorder"}))
        # timelapse badges
        for c in body:
            if c.effects.get("timelapse"):
                end = min(c.body_end, c.effects.get("orig_end", c.body_end), b_end) - 0.1
                if end - c.body_start > 0.6:
                    tl.texts.append(TextEvent("badge", c.body_start + 0.15, end, f"▶▶ x{int(c.effects['timelapse'])}"))
        # outro / end card
        if self.settings.outro and plan.outro_text:
            out_end = total - 0.35 - endscreen
            if out_end - (b_end + 0.35) > 0.8:
                tl.texts.append(TextEvent("outro", b_end + 0.35, out_end, plan.outro_text,
                                          plan.outro_sub if st.outro_cta else "", template=st.outro_style))
        if endscreen > 0:
            tl.texts.append(TextEvent("endscreen", total - endscreen - 0.2, total - 0.1,
                                      "다음 영상에서 또 만나요" if ko else "See you in the next video",
                                      template="endscreen"))
        tl.texts.sort(key=lambda e: e.start)

    # ------------------------------------------------------------------ bumps, sfx, audio cuts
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

    def _sfx(self, tl: Timeline, h_end: float, i_end: float, bumpers):
        st = self.style
        if not self.settings.sfx:
            return
        for tr in tl.transitions:
            mid = (tr.start + tr.end) / 2
            if tr.kind in MOVING_TRANSITIONS and st.whoosh > 0:
                tl.sfx.append(SfxEvent(mid, "whoosh", 0.55 * st.whoosh, max(0.3, min(0.6, tr.duration * 1.4)),
                                       tr.direction))
            elif tr.kind in ("glitch", "rgb_split") and st.whoosh > 0:
                tl.sfx.append(SfxEvent(mid, "glitch", 0.4 * st.whoosh))
            elif tr.kind in ("flash", "film_burn") and st.whoosh > 0:
                tl.sfx.append(SfxEvent(mid, "whoosh", 0.4 * st.whoosh, 0.35, 1))
        for clip, ch in bumpers:
            if st.chapter_style == "bold":
                tl.sfx.append(SfxEvent(clip.body_start + 0.12, "impact", 0.45 * max(0.4, st.impact)))
            elif st.chapter_style in ("card", "number") and st.whoosh > 0:
                tl.sfx.append(SfxEvent(clip.body_start + 0.02, "soft", 0.35))
        title = next((t for t in tl.texts if t.kind == "title"), None)
        if title and st.impact > 0:
            kind = "impact" if st.intro in ("impact", "shorts", "pop", "montage") else "soft"
            at = title.start + (0.12 if kind == "impact" else 0.3)
            if st.intro == "montage":
                at = title.start + (title.end - title.start) * float(title.extra.get("reveal", 0.5))
            tl.sfx.append(SfxEvent(at, kind, 0.6 * st.impact))
        if st.captions.animation == "pop" and st.whoosh > 0:
            for ev in tl.texts:
                if ev.kind == "story":
                    tl.sfx.append(SfxEvent(ev.start, "pop", 0.35))

    def _audio_cuts(self, tl: Timeline):
        """J-cuts: a speaking clip's voice starts a moment before its picture (L-cut for the tail)."""
        seq = sorted([c for c in tl.clips if c.role in ("body",)], key=lambda c: c.body_start)
        for a, b in zip(seq, seq[1:]):
            if b.speech and not a.speech and b.kind == "video":
                lead = min(0.45, (a.body_end - a.body_start) * 0.35, b.src_start / max(1e-3, b.speed))
                if lead >= 0.12:
                    b.effects["audio_lead"] = round(lead, 3)
            if a.speech and not b.speech and a.kind == "video":
                item = next((i for i in self.items if i.id == a.item_id), None)
                if item is not None:
                    room = item.duration - (a.src_start + (a.end - a.start) * a.speed)
                    tail = min(0.4, max(0.0, room))
                    if tail >= 0.12:
                        a.effects["audio_tail"] = round(tail, 3)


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
        self.beats = np.asarray(beats, dtype=float)
        self.downbeats = np.asarray(downbeats, dtype=float)
        self.sections = sections
        self.duration = duration
        self._bars = np.asarray(bar_times, dtype=float)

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

    def shifted(self, offset: float) -> "MusicGrid":
        secs = [Section(s.name, s.bars, s.energy, s.start + offset, s.end + offset) for s in self.sections]
        return MusicGrid(self.bpm, self.beats + offset, self.downbeats + offset, secs, self.duration + offset,
                         self._bars + offset)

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
