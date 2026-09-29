"""AI music composer.

Writes an original, royalty-free track whose structure is laid out to fit the video: an intro
under the title card, verses/builds/choruses under the body (the "drop" lands where the
content starts) and a real ending chord under the outro. Because the composer knows the exact
beat grid, the editor can cut precisely on the beat.

Music theory used: diatonic progressions popular in each genre (I-V-vi-IV, vi-IV-I-V, the
IV-V-iii-vi "royal road" common in K-pop/ballads, ii-V-I for lo-fi), nearest-voice chord
voicing, and a single 8-bar melodic theme (A A' A cadence) that is re-harmonised onto every
chorus so the song feels composed rather than random.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import SR, synth
from .dsp import (as_stereo, compress, convolve_reverb, delay, fade, highpass, lowpass, make_reverb_ir,
                  normalize_loudness, pan, soft_clip)

MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

GENRES = {
    "edm": {"mode": "minor", "bpm": (124, 128), "keys": [9, 0, 2, 4, 5, 7],
            "verse": [[0, 5, 2, 6], [0, 3, 5, 6]], "chorus": [[0, 5, 2, 6], [5, 6, 0, 0], [5, 2, 6, 0]],
            "reverb": 2.0, "swing": 0.0},
    "pop": {"mode": "major", "bpm": (106, 116), "keys": [0, 2, 5, 7, 9],
            "verse": [[0, 5, 3, 4], [0, 3, 5, 4]], "chorus": [[0, 4, 5, 3], [5, 3, 0, 4]],
            "reverb": 1.8, "swing": 0.0},
    "acoustic": {"mode": "major", "bpm": (96, 106), "keys": [0, 2, 7, 9],
                 "verse": [[0, 3, 5, 4], [0, 5, 3, 4]], "chorus": [[0, 4, 5, 3], [3, 0, 4, 5]],
                 "reverb": 1.6, "swing": 0.0},
    "cinematic": {"mode": "minor", "bpm": (80, 90), "keys": [2, 4, 5, 7, 9],
                  "verse": [[0, 5, 3, 6], [0, 5, 2, 6]], "chorus": [[0, 5, 2, 6], [5, 2, 6, 0], [0, 3, 5, 6]],
                  "reverb": 3.4, "swing": 0.0},
    "piano": {"mode": "major", "bpm": (68, 76), "keys": [0, 2, 5, 7, 3],
              "verse": [[0, 4, 5, 3], [0, 5, 3, 4]], "chorus": [[3, 4, 2, 5], [0, 4, 5, 3], [5, 3, 0, 4]],
              "reverb": 2.8, "swing": 0.0},
    "lofi": {"mode": "major", "bpm": (78, 86), "keys": [0, 2, 5, 7, 3],
             "verse": [[1, 4, 0, 5], [0, 5, 1, 4]], "chorus": [[3, 2, 5, 0], [3, 4, 2, 5], [1, 4, 0, 5]],
             "reverb": 1.6, "swing": 0.16},
}

# per-genre mix levels, tuned against a pink-noise-like long-term spectrum target
GENRE_LEVELS = {
    "edm": {"kick": 0.72, "bass": 0.42, "chords": 0.75, "lead": 0.78, "pluck": 0.62, "pad": 0.5, "clap": 0.72},
    "pop": {"kick": 0.8, "bass": 0.6, "chords": 0.62, "lead": 0.6},
    "acoustic": {"kick": 0.75, "bass": 0.45, "chords": 1.25, "lead": 0.42, "snare": 0.7, "hat": 0.6},
    "cinematic": {"kick": 0.55, "bass": 0.4, "perc": 0.65, "low": 0.45, "strings": 0.7, "lead": 0.7},
    "piano": {"piano": 0.62, "cello": 0.3, "strings": 0.42, "melody": 0.8, "kick": 0.7},
    "lofi": {"keys": 0.62, "bass": 0.7, "kick": 0.9},
}

SECTION_ENERGY = {"hook": 0.85, "intro": 0.3, "verse": 0.55, "build": 0.72, "chorus": 1.0, "break": 0.4,
                  "outro": 0.35}


@dataclass
class Section:
    name: str
    bars: int
    energy: float = 0.5
    start: float = 0.0
    end: float = 0.0


@dataclass
class MusicResult:
    audio: np.ndarray
    sr: int
    bpm: float
    beats: np.ndarray
    downbeats: np.ndarray
    sections: list
    duration: float
    genre: str = ""
    key: str = ""
    generated: bool = True
    bar_energy: list = field(default_factory=list)

    def energy_at(self, t: float) -> float:
        for s in self.sections:
            if s.start <= t < s.end:
                return s.energy
        return self.sections[-1].energy if self.sections else 0.5

    def section_at(self, t: float) -> Section | None:
        for s in self.sections:
            if s.start <= t < s.end:
                return s
        return None


# --------------------------------------------------------------------------- structure

def plan_sections(total_seconds: float, bpm: float, hook_bars: int = 0, intro_bars: int = 2,
                  outro_bars: int = 2) -> list[Section]:
    bar = 240.0 / bpm
    fixed = hook_bars + intro_bars + outro_bars
    total_bars = max(fixed + 2, int(round(total_seconds / bar)))
    return sections_from_bars(hook_bars, intro_bars, total_bars - fixed, outro_bars, bpm)


def sections_from_bars(hook_bars: int, intro_bars: int, body: int, outro_bars: int, bpm: float) -> list[Section]:
    bar = 240.0 / bpm
    secs: list[Section] = []
    if hook_bars:
        secs.append(Section("hook", hook_bars))
    if intro_bars:
        secs.append(Section("intro", intro_bars))
    secs += _layout_body(body)
    if outro_bars:
        secs.append(Section("outro", outro_bars))
    for s in secs:
        s.energy = SECTION_ENERGY[s.name]
    t = 0.0
    for s in secs:
        s.start = t
        t += s.bars * bar
        s.end = t
    return secs


def _layout_body(b: int) -> list[Section]:
    if b <= 6:
        return [Section("chorus", b)]
    if b <= 12:
        v = max(2, (b // 2) // 2 * 2)
        return [Section("verse", v), Section("chorus", b - v)]
    if b <= 30:
        build = 2 if b < 16 else 4
        v = max(4, ((b - build) * 2 // 5) // 2 * 2)
        return [Section("verse", v), Section("build", build), Section("chorus", b - v - build)]
    cycles = 2 if b <= 64 else 3 if b <= 96 else 4
    avail = b - 4 * cycles - 4 * (cycles - 1)
    per = avail / cycles
    verse = max(4, int(per * 0.4) // 2 * 2)
    chorus = max(4, int(per) - verse)
    out: list[Section] = []
    for c in range(cycles):
        out += [Section("verse", verse), Section("build", 4), Section("chorus", chorus)]
        if c < cycles - 1:
            out.append(Section("break", 4))
    out[-1].bars += b - sum(s.bars for s in out)
    if out[-1].bars < 4:
        out[0].bars -= 4 - out[-1].bars
        out[-1].bars = 4
    return out


# --------------------------------------------------------------------------- helpers

class Track:
    def __init__(self, n: int, gain: float = 1.0, reverb: float = 0.0, echo: float = 0.0, sidechain: float = 0.0,
                 hp: float | None = None, lp: float | None = None):
        self.buf = np.zeros((n, 2), np.float32)
        self.gain, self.reverb, self.echo, self.sidechain, self.hp, self.lp = gain, reverb, echo, sidechain, hp, lp

    def add(self, audio: np.ndarray, t: float, gain: float = 1.0, pan_pos: float = 0.0):
        i = int(round(t * SR))
        n = len(self.buf)
        if i >= n or i + len(audio) <= 0:
            return
        st = pan(audio * gain, pan_pos) if audio.ndim == 1 else as_stereo(audio) * gain
        if i < 0:
            st = st[-i:]
            i = 0
        j = min(n, i + len(st))
        self.buf[i:j] += st[: j - i]

    def render(self) -> np.ndarray:
        y = self.buf
        if self.hp:
            y = highpass(y, self.hp, 2)
        if self.lp:
            y = lowpass(y, self.lp, 2)
        return y * self.gain


@dataclass
class Chord:
    degree: int
    pcs: list          # pitch classes (0-11), root first
    root: int          # absolute pitch class of the root
    steps: list        # scale steps of chord tones (mod 7)


class Composer:
    def __init__(self, genre: str, bpm: float, sections: list[Section], seed: int = 0, tail: float = 2.4):
        if genre not in GENRES:
            genre = "pop"
        self.genre = genre
        self.cfg = GENRES[genre]
        self.rng = np.random.default_rng(seed)
        self.bpm = float(bpm)
        self.beat = 60.0 / self.bpm
        self.bar_len = 4 * self.beat
        self.sections = sections
        self.mode = MAJOR if self.cfg["mode"] == "major" else MINOR
        self.key = int(self.rng.choice(self.cfg["keys"]))
        self.n_bars = sum(s.bars for s in sections)
        self.total = self.n_bars * self.bar_len + tail
        self.n = int(self.total * SR)
        self.kicks: list[float] = []
        self.gaps: list[tuple[float, float]] = []
        self.tracks: dict[str, Track] = {}
        self.prog_verse = self.cfg["verse"][int(self.rng.integers(len(self.cfg["verse"])))]
        self.prog_chorus = self.cfg["chorus"][int(self.rng.integers(len(self.cfg["chorus"])))]
        self.bars = self._assign_chords()
        self.theme = self._make_theme()

    # ---- basic music helpers
    def T(self, bar: float, beat: float = 0.0, swing: bool = True) -> float:
        if swing and self.cfg["swing"]:
            frac = beat % 1.0
            if abs(frac - 0.5) < 1e-6 or abs(frac - 0.75) < 1e-6 or abs(frac - 0.25) < 1e-6:
                beat += self.cfg["swing"] * (0.5 if abs(frac - 0.5) < 1e-6 else 0.25)
        return (bar * 4 + beat) * self.beat

    def track(self, name: str, **kw) -> Track:
        if name not in self.tracks:
            self.tracks[name] = Track(self.n, **kw)
        return self.tracks[name]

    def chord(self, degree: int, seventh: bool = False) -> Chord:
        steps = [(degree + k) % 7 for k in ((0, 2, 4, 6) if seventh else (0, 2, 4))]
        pcs = [(self.key + self.mode[s]) % 12 for s in steps]
        return Chord(degree, pcs, pcs[0], steps)

    def _assign_chords(self):
        bars = []
        seventh = self.genre == "lofi"
        for s in self.sections:
            if s.name in ("chorus", "hook"):
                prog = self.prog_chorus
            elif s.name == "build":
                prog = [3, 4] if self.cfg["mode"] == "major" else [5, 6]
            elif s.name == "outro":
                prog = [3, 0] if self.cfg["mode"] == "major" else [5, 0]
            else:
                prog = self.prog_verse
            for i in range(s.bars):
                if s.name == "outro":
                    deg = prog[-1] if i == s.bars - 1 else prog[min(i, len(prog) - 2)]
                else:
                    deg = prog[i % len(prog)]
                bars.append({"section": s, "i": i, "chord": self.chord(deg, seventh)})
        return bars

    def voicing(self, ch: Chord, prev: list[int] | None, lo: int = 55, hi: int = 79, center: int = 66) -> list[int]:
        best, best_score = None, 1e9
        pcs = ch.pcs
        for inv in range(len(pcs)):
            order = pcs[inv:] + pcs[:inv]
            for base in range(lo - 12, hi):
                if base % 12 != order[0]:
                    continue
                notes = [base]
                for pc in order[1:]:
                    nxt = notes[-1] + ((pc - notes[-1]) % 12 or 12)
                    notes.append(nxt)
                if notes[0] < lo or notes[-1] > hi:
                    continue
                if prev and len(prev) == len(notes):
                    score = sum(abs(a - b) for a, b in zip(sorted(notes), sorted(prev)))
                else:
                    score = abs(np.mean(notes) - center) * 1.5
                if score < best_score:
                    best, best_score = notes, score
        return best or [60 + pc for pc in pcs]

    def bass_note(self, ch: Chord, low: int = 33) -> int:
        return low + ((ch.root - low) % 12)

    def step_to_midi(self, s: int, base: int = 48) -> int:
        return base + self.key + 12 * (s // 7) + self.mode[s % 7]

    # ---- theme (melody) -------------------------------------------------------------
    def _make_theme(self):
        busy = [[0, 3, 6, 8, 10, 12], [0, 2, 4, 6, 8, 11, 14], [0, 3, 6, 10, 12], [0, 4, 6, 8, 12, 14],
                [0, 2, 6, 8, 10, 14], [0, 3, 6, 8, 12]]
        calm = [[0, 8], [0, 6, 8, 12], [0, 4, 8], [0, 8, 12], [0, 4, 6, 8]]
        slow = self.genre in ("piano", "cinematic")
        lib_a = calm if slow else busy
        lib_b = [[0, 8], [0, 4, 8], [0, 6], [0, 8, 12]] if slow else [[0, 4, 8], [0, 6, 8], [0, 2, 4, 8], [0, 8, 10]]
        pa = lib_a[int(self.rng.integers(len(lib_a)))]
        pb = lib_b[int(self.rng.integers(len(lib_b)))]
        cadence = [0, 8] if not slow else [0]
        # rhythm skeleton for 8 bars: (bar, slot)
        rhythm = []
        for b, pat in enumerate([pa, pb, pa, pb, pa, pb, pa, cadence]):
            for s in pat:
                rhythm.append((b, s))
        # pitch contour in scale steps (relative to key, octave 5 ~ step 7..14)
        steps = []
        cur = 9 + int(self.rng.integers(-1, 2))
        direction = 1
        for idx, (b, s) in enumerate(rhythm):
            if idx > 0:
                if s in (0, 8):
                    mv = 0
                else:
                    mv = int(self.rng.choice([1, 2, 0, 3], p=[0.55, 0.25, 0.1, 0.1]))
                if self.rng.random() < 0.22:
                    direction *= -1
                cur = int(np.clip(cur + direction * mv, 5, 14))
                if cur in (5, 14):
                    direction *= -1
            steps.append(cur)
        motif = steps[: len(pa) + len(pb)]
        # A A' A cadence: repeat the first 2-bar motif, keep the ending distinct
        out = []
        k = 0
        for idx, (b, s) in enumerate(rhythm):
            if b < 6:
                src = motif[k % len(motif)]
                k += 1
                if b in (2, 3):  # A' -> shift by a third for variety
                    src = src + (1 if self.rng.random() < 0.5 else 0)
                out.append((b, s, src))
            else:
                out.append((b, s, steps[idx]))
        return out

    def melody_notes(self, start_bar: int, bars: int, octave_shift: int = 0, legato: float = 0.92):
        """Re-harmonise the 8-bar theme onto ``bars`` bars starting at ``start_bar``."""
        notes = []
        theme = self.theme
        for rep in range(int(np.ceil(bars / 8))):
            for i, (b, s, st) in enumerate(theme):
                bar = rep * 8 + b
                if bar >= bars:
                    break
                gbar = start_bar + bar
                ch = self.bars[min(gbar, len(self.bars) - 1)]["chord"]
                step = st
                if s in (0, 8):  # strong beats -> nearest chord tone
                    cands = [c + 7 * o for c in ch.steps for o in range(0, 3)]
                    step = min(cands, key=lambda c: (abs(c - st), c))
                last_of_phrase = (b == 7) and (i == len(theme) - 1 or theme[i + 1][0] != 7)
                if b == 7 and last_of_phrase:
                    root_steps = [ch.steps[0] + 7 * o for o in range(0, 3)]
                    step = min(root_steps, key=lambda c: abs(c - st))
                # duration until next onset
                nxt = None
                for (b2, s2, _) in theme[i + 1:]:
                    nxt = (b2 - b) * 16 + (s2 - s)
                    break
                slots = nxt if nxt is not None else (16 - s)
                if last_of_phrase:
                    slots = 16 - s
                dur = slots * self.beat / 4 * (legato if not last_of_phrase else 1.0)
                notes.append((gbar, s / 4.0, self.step_to_midi(step, 48 + 12 * octave_shift), dur))
        return notes

    # ---- drums -----------------------------------------------------------------------
    def hit(self, name: str, sample: np.ndarray, bar: int, beat: float, gain: float = 1.0, pan_pos: float = 0.0,
            reverb: float = 0.0, humanize: float = 0.004, is_kick: bool = False):
        t = self.T(bar, beat) + float(self.rng.normal(0, humanize)) * (0 if is_kick else 1)
        tr = self.track(name, reverb=reverb)
        tr.add(sample, max(0.0, t), gain * float(self.rng.uniform(0.9, 1.05)), pan_pos)
        if is_kick:
            self.kicks.append(t)

    def notes(self, name: str, inst, bar: int, beat: float, midis, dur: float, vel: float = 0.7,
              gain: float = 1.0, pan_pos: float = 0.0, strum: float = 0.0, **track_kw):
        tr = self.track(name, **track_kw)
        d = round(max(0.05, dur), 2)
        v = round(float(np.clip(vel, 0.1, 1.0)), 1)
        for k, m in enumerate(midis):
            t = self.T(bar, beat) + k * strum + float(self.rng.normal(0, 0.003))
            tr.add(inst(int(m), d, v), max(0.0, t), gain * (0.85 + 0.3 * v), pan_pos)

    # ---- arrangement -----------------------------------------------------------------
    def arrange(self):
        getattr(self, f"_arrange_{self.genre}")()

    def _section_iter(self):
        g = 0
        for s in self.sections:
            yield s, g
            g += s.bars

    def _common_fx(self, s: Section, g: int, crash_gain: float = 0.8, riser_gain: float = 0.7):
        """Crash on chorus starts, riser + gap before a drop, impact/downlifter after the hook."""
        if s.name in ("chorus",) and g > 0:
            self.hit("fx", synth.crash(), g, 0, crash_gain, reverb=0.25)
        if s.name == "build":
            dur = s.bars * self.bar_len
            self.track("fx").add(synth.riser(dur, seed=g), self.T(g, 0), riser_gain)
            self.gaps.append((self.T(g + s.bars, 0) - self.beat * 0.5, self.T(g + s.bars, 0)))
        if s.name == "intro" and g > 0:
            self.track("fx").add(synth.downlifter(self.bar_len * 1.2), self.T(g, 0), 0.5)
        if s.name == "intro" and s.bars >= 1 and self.genre in ("edm", "pop", "cinematic"):
            dur = min(s.bars * self.bar_len, self.bar_len * 2)
            self.track("fx").add(synth.riser(dur, seed=g + 7), self.T(g + s.bars, 0) - dur, riser_gain * 0.6)
        if s.name == "outro":
            last = g + s.bars - 1
            self.hit("fx", synth.crash(), last, 0, crash_gain * 0.8, reverb=0.35)

    def _arrange_edm(self):
        K, S, CL, HC, HO = synth.kick("edm"), synth.snare("edm"), synth.clap(), synth.hat(False), synth.hat(True)
        prev = None
        for s, g in self._section_iter():
            self._common_fx(s, g)
            for i in range(s.bars):
                bar = g + i
                ch = self.bars[bar]["chord"]
                voice = self.voicing(ch, prev, 55, 76)
                prev = voice
                bn = self.bass_note(ch, 33)
                e = s.name
                last_bar = (i == s.bars - 1)
                if e in ("chorus", "hook"):
                    for b in range(4):
                        self.hit("kick", K, bar, b, 1.0, is_kick=True)
                        self.hit("hat", HO, bar, b + 0.5, 0.55, pan_pos=0.15)
                        for q in (0.25, 0.75):
                            self.hit("hat", HC, bar, b + q, 0.25, pan_pos=-0.2)
                    self.hit("clap", CL, bar, 1, 0.9, reverb=0.2)
                    self.hit("clap", CL, bar, 3, 0.9, reverb=0.2)
                    for b in range(8):
                        self.notes("bass", lambda m, d, v: synth.bass(m, d, v, "saw"), bar, b * 0.5 + 0.25 * 0,
                                   [bn + (12 if b % 2 else 0)], self.beat * 0.45, 0.9, 0.95, sidechain=0.85)
                    self.notes("chords", synth.supersaw, bar, 0, voice, self.bar_len * 0.98, 0.8, 0.8,
                               sidechain=0.8, reverb=0.25, hp=180)
                    if last_bar and i % 4 == 3:
                        for q in (3.0, 3.25, 3.5, 3.75):
                            self.hit("snare", S, bar, q, 0.35 + 0.15 * (q - 3), reverb=0.2)
                elif e == "verse":
                    for b in (0, 2):
                        self.hit("kick", K, bar, b, 0.9, is_kick=True)
                    if i >= s.bars // 2:
                        self.hit("clap", CL, bar, 1, 0.55, reverb=0.25)
                        self.hit("clap", CL, bar, 3, 0.55, reverb=0.25)
                    for b in range(8):
                        self.hit("hat", HC, bar, b * 0.5, 0.35 if b % 2 else 0.2, pan_pos=-0.15)
                    self.notes("bass", lambda m, d, v: synth.bass(m, d, v, "sub"), bar, 0, [bn], self.bar_len * 0.95,
                               0.8, 0.9, sidechain=0.5)
                    self.notes("pad", synth.pad, bar, 0, voice, self.bar_len, 0.6, 0.55, sidechain=0.5, reverb=0.3)
                elif e == "build":
                    n_hits = [4, 8, 16, 16][min(3, int(4 * i / max(1, s.bars)))]
                    for k in range(n_hits):
                        b = k * 4.0 / n_hits
                        if last_bar and b >= 3.5:
                            continue
                        prog = (i * 4 + b) / (s.bars * 4)
                        self.hit("snare", S, bar, b, 0.25 + 0.55 * prog, reverb=0.25)
                    if not last_bar:
                        for b in range(4):
                            self.hit("kick", K, bar, b, 0.8, is_kick=True)
                    self.notes("pad", synth.pad, bar, 0, voice, self.bar_len, 0.7, 0.6, reverb=0.3)
                    self.notes("bass", lambda m, d, v: synth.bass(m, d, v, "sub"), bar, 0, [bn],
                               self.bar_len * (0.85 if last_bar else 0.95), 0.8, 0.8)
                elif e in ("intro", "break"):
                    self.notes("pad", synth.pad, bar, 0, voice, self.bar_len, 0.6, 0.7, reverb=0.35)
                    if e == "break":
                        for b in range(8):
                            self.hit("hat", HC, bar, b * 0.5, 0.15)
                elif e == "outro":
                    if last_bar:
                        self.notes("pad", synth.pad, bar, 0, voice, self.bar_len * 1.5, 0.7, 0.8, reverb=0.4)
                        self.notes("bass", lambda m, d, v: synth.bass(m, d, v, "sub"), bar, 0, [bn], self.bar_len,
                                   0.8, 0.8)
                        self.hit("kick", K, bar, 0, 0.9, is_kick=False)
                    else:
                        self.notes("pad", synth.pad, bar, 0, voice, self.bar_len, 0.6, 0.7, reverb=0.35)
                        for b in (0, 2):
                            self.hit("kick", K, bar, b, 0.7, is_kick=True)
                # pluck arpeggio (verse, build, chorus, break, intro)
                if e in ("verse", "build", "chorus", "hook", "break", "intro"):
                    pattern = [0, 1, 2, 1, 3 % len(voice), 1, 2, 1]
                    step = 0.25 if e in ("chorus", "hook", "build") else 0.5
                    count = int(4 / step)
                    for k in range(count):
                        m = voice[pattern[k % len(pattern)] % len(voice)] + 12
                        vel = 0.75 if k % 2 == 0 else 0.55
                        self.notes("pluck", synth.pluck, bar, k * step, [m], step * self.beat * 0.9, vel,
                                   0.42 if e in ("chorus", "hook") else 0.5, pan_pos=0.25 if k % 2 else -0.25,
                                   reverb=0.3, echo=0.18, sidechain=0.5, hp=250,
                                   lp=None)
            if s.name in ("chorus", "hook"):
                for (bar, beat, m, d) in self.melody_notes(g, s.bars, octave_shift=1):
                    self.notes("lead", synth.supersaw, bar, beat, [m], d, 0.85, 0.75, reverb=0.25, echo=0.22, hp=300)

    def _arrange_pop(self, acoustic: bool = False):
        K = synth.kick("pop" if not acoustic else "soft")
        S, CL, HC, HO = synth.snare("pop"), synth.clap(), synth.hat(False), synth.hat(True)
        SH, SN = synth.shaker(), synth.snap()
        prev = None
        chord_inst = synth.guitar if acoustic else synth.pluck
        lead_inst = synth.whistle if acoustic else synth.bell
        for s, g in self._section_iter():
            self._common_fx(s, g, crash_gain=0.6 if acoustic else 0.75, riser_gain=0.45 if acoustic else 0.6)
            for i in range(s.bars):
                bar = g + i
                ch = self.bars[bar]["chord"]
                voice = self.voicing(ch, prev, 52 if acoustic else 55, 76)
                prev = voice
                bn = self.bass_note(ch, 33)
                e = s.name
                last_bar = i == s.bars - 1
                full = e in ("chorus", "hook")
                if e in ("verse", "chorus", "hook", "build"):
                    for b in ([0, 1.5, 2] if not full else [0, 1.5, 2, 2.75]):
                        if e == "build" and last_bar and b >= 2:
                            continue
                        self.hit("kick", K, bar, b, 0.95 if b == 0 else 0.8, is_kick=True)
                    back = SN if acoustic else S
                    for b in (1, 3):
                        if e == "build" and last_bar and b == 3:
                            continue
                        self.hit("snare", back, bar, b, 0.8 if full else 0.65, reverb=0.2)
                        if full:
                            self.hit("clap", CL, bar, b, 0.55, reverb=0.25)
                    for k in range(16 if (acoustic or full) else 8):
                        step = 0.25 if (acoustic or full) else 0.5
                        inst = SH if acoustic else HC
                        self.hit("hat", inst, bar, k * step, (0.5 if k % 2 else 0.3) * (1.0 if full else 0.8),
                                 pan_pos=0.3)
                    if full and not acoustic:
                        self.hit("hat", HO, bar, 3.5, 0.35, pan_pos=-0.2)
                    if e == "build":
                        n_hits = 8 if i < s.bars - 1 else 16
                        for k in range(n_hits):
                            b = k * 4 / n_hits
                            if last_bar and b >= 3.5:
                                continue
                            self.hit("snare", S, bar, b, 0.2 + 0.4 * (i * 4 + b) / (s.bars * 4), reverb=0.2)
                    if not last_bar or e != "build":
                        if i % 4 == 3 and e != "build":
                            for q in (3.5, 3.75):
                                self.hit("snare", S, bar, q, 0.4, reverb=0.2)
                # bass
                if e in ("verse", "chorus", "hook", "build"):
                    rhythm = [(0, 1.2), (1.5, 0.45), (2, 1.2), (3.5, 0.4)] if full else [(0, 1.4), (2, 1.4)]
                    for b, d in rhythm:
                        m = bn + (12 if (full and b == 3.5) else 0)
                        self.notes("bass", lambda mm, dd, vv: synth.bass(mm, dd, vv, "upright" if acoustic else "pluck"),
                                   bar, b, [m], d * self.beat, 0.85, 1.0, sidechain=0.25 if not acoustic else 0.0)
                elif e == "outro" and last_bar:
                    self.notes("bass", lambda mm, dd, vv: synth.bass(mm, dd, vv, "upright"), bar, 0, [bn],
                               self.bar_len, 0.8, 1.0)
                # chords
                if acoustic:
                    strums = [(0, 1, 0.85), (1, -1, 0.5), (1.5, 1, 0.65), (2.5, -1, 0.5), (3, 1, 0.7), (3.5, -1, 0.5)]
                    if e in ("intro", "break", "outro"):
                        strums = [(0, 1, 0.75), (2, 1, 0.6)]
                    if e == "outro" and last_bar:
                        strums = [(0, 1, 0.8)]
                    for b, direction, v in strums:
                        notes = voice if direction > 0 else voice[::-1]
                        d = self.beat * (2.0 if e in ("intro", "break") else 0.9)
                        if e == "outro" and last_bar:
                            d = self.bar_len * 1.4
                        self.notes("chords", chord_inst, bar, b, notes, d, v, 0.8, strum=0.014, reverb=0.2, hp=110)
                else:
                    stabs = [0, 0.75, 1.5, 2.5, 3.0] if full or e == "build" else [0, 1.5, 2.5]
                    if e in ("intro", "break"):
                        stabs = [0, 1.5, 2.5]
                    if e == "outro" and last_bar:
                        stabs = [0]
                    for b in stabs:
                        d = self.beat * (0.6 if b != 0 else 0.9)
                        if e == "outro" and last_bar:
                            d = self.bar_len
                        self.notes("chords", chord_inst, bar, b, [m + 12 for m in voice], d, 0.75, 0.5,
                                   reverb=0.25, sidechain=0.3, hp=220)
                    if full or e in ("intro", "break", "outro"):
                        self.notes("pad", synth.pad, bar, 0, voice, self.bar_len, 0.6, 0.45 if full else 0.55,
                                   reverb=0.3, sidechain=0.3)
                if e == "outro" and not last_bar:
                    self.hit("kick", K, bar, 0, 0.7, is_kick=True)
                    self.hit("snare", SN if acoustic else S, bar, 1, 0.45, reverb=0.3)
                if e == "outro" and last_bar:
                    self.hit("kick", K, bar, 0, 0.9)
            if s.name in ("chorus", "hook"):
                for (bar, beat, m, d) in self.melody_notes(g, s.bars, octave_shift=1):
                    self.notes("lead", lead_inst, bar, beat, [m], d, 0.8, 0.9 if acoustic else 0.75,
                               reverb=0.3, echo=0.2, hp=300)
            if s.name == "verse" and not acoustic:
                for (bar, beat, m, d) in self.melody_notes(g, min(s.bars, 4)):
                    self.notes("counter", synth.marimba, bar, beat, [m], d, 0.6, 0.45, reverb=0.3, pan_pos=0.3)

    def _arrange_acoustic(self):
        self._arrange_pop(acoustic=True)

    def _arrange_cinematic(self):
        BOOM, TK, HC = synth.kick("boom"), synth.taiko(), synth.hat(False)
        prev = None
        for s, g in self._section_iter():
            self._common_fx(s, g, crash_gain=0.55, riser_gain=0.55)
            if s.name == "chorus" and g > 0:
                self.track("fx").add(synth.impact(), self.T(g, 0), 0.7)
            if s.name == "build":
                self.track("fx").add(synth.reverse_cymbal(self.bar_len), self.T(g + s.bars, 0) - self.bar_len, 0.6)
            for i in range(s.bars):
                bar = g + i
                ch = self.bars[bar]["chord"]
                voice = self.voicing(ch, prev, 50, 72)
                prev = voice
                bn = self.bass_note(ch, 33)
                e = s.name
                last_bar = i == s.bars - 1
                # strings bed everywhere
                vel = {"intro": 0.35, "verse": 0.5, "build": 0.6, "chorus": 0.85, "hook": 0.85, "break": 0.4,
                       "outro": 0.4}[e]
                dur = self.bar_len * (1.6 if (e == "outro" and last_bar) else 1.0)
                self.notes("strings", synth.strings, bar, 0, voice, dur, vel, 0.7, reverb=0.45)
                self.notes("low", synth.strings, bar, 0, [bn + 12], dur, vel, 0.5, reverb=0.35)
                if e in ("verse", "chorus", "hook", "build"):
                    self.notes("bass", lambda m, d, v: synth.bass(m, d, v, "sub"), bar, 0, [bn], self.bar_len * 0.95,
                               0.7, 0.8)
                if e in ("verse", "break", "intro", "outro"):
                    # sparse piano: broken chord quarter notes
                    tones = sorted(voice)
                    for k, b in enumerate((0, 1, 2, 3) if e != "intro" else (0, 2)):
                        m = tones[k % len(tones)] + 12
                        self.notes("piano", synth.piano, bar, b, [m], self.beat * 1.8, 0.45, 0.8, reverb=0.5)
                    if e == "verse":
                        self.hit("kick", BOOM, bar, 0, 0.6, reverb=0.3, is_kick=True)
                        for k in range(8):
                            self.hit("tick", HC, bar, k * 0.5, 0.12 if k % 2 else 0.2, pan_pos=0.4)
                if e == "build":
                    for k in range(16):
                        m = sorted(voice)[k % 3] + 12
                        self.notes("ostinato", synth.strings, bar, k * 0.25, [m], self.beat * 0.2,
                                   0.4 + 0.5 * (i * 16 + k) / (s.bars * 16), 0.5, reverb=0.3,
                                   pan_pos=-0.3 if k % 2 else 0.3)
                    for b in ([0, 2] if i < s.bars - 1 else [0, 1, 2, 2.5, 3, 3.25, 3.5]):
                        self.hit("perc", TK, bar, b, 0.5 + 0.1 * i, reverb=0.4)
                if e in ("chorus", "hook"):
                    for b in (0, 1.5, 2.5, 3):
                        self.hit("perc", TK, bar, b, 0.85 if b == 0 else 0.6, reverb=0.4)
                    self.hit("kick", BOOM, bar, 0, 0.9, reverb=0.3, is_kick=True)
                    self.hit("kick", BOOM, bar, 2, 0.7, reverb=0.3, is_kick=True)
                    for k in range(8):
                        m = sorted(voice)[k % 3] + (12 if k % 4 < 2 else 0)
                        self.notes("ostinato", synth.strings, bar, k * 0.5, [m], self.beat * 0.4, 0.8, 0.45,
                                   reverb=0.3, pan_pos=-0.35 if k % 2 else 0.35)
                    self.notes("high", synth.strings, bar, 0, [m + 12 for m in voice], self.bar_len, 0.7, 0.35,
                               reverb=0.5)
                if e == "outro" and last_bar:
                    self.notes("piano", synth.piano, bar, 0, [bn + 24] + [m + 12 for m in voice], self.bar_len * 1.5,
                               0.5, 0.8, reverb=0.55, strum=0.03)
                    self.hit("kick", BOOM, bar, 0, 0.7, reverb=0.4)
            if s.name in ("chorus", "hook"):
                for (bar, beat, m, d) in self.melody_notes(g, s.bars, octave_shift=0, legato=1.0):
                    self.notes("lead", synth.strings, bar, beat, [m], max(d, self.beat * 0.9), 0.8, 0.6,
                               reverb=0.5, hp=250)
                    self.notes("lead_pno", synth.piano, bar, beat, [m + 12], d, 0.55, 0.5, reverb=0.5)
            if s.name == "break":
                for (bar, beat, m, d) in self.melody_notes(g, s.bars):
                    self.notes("lead_pno", synth.piano, bar, beat, [m + 12], d, 0.5, 0.6, reverb=0.55)

    def _arrange_piano(self):
        KS, RIM, SH = synth.kick("soft"), synth.rim(), synth.shaker()
        prev = None
        for s, g in self._section_iter():
            if s.name == "chorus" and g > 0:
                self.hit("fx", synth.crash(), g, 0, 0.35, reverb=0.4)
            if s.name == "build":
                self.track("fx").add(synth.reverse_cymbal(self.bar_len), self.T(g + s.bars, 0) - self.bar_len, 0.4)
            for i in range(s.bars):
                bar = g + i
                ch = self.bars[bar]["chord"]
                voice = self.voicing(ch, prev, 55, 74)
                prev = voice
                bn = self.bass_note(ch, 36)
                e = s.name
                last_bar = i == s.bars - 1
                # broken-chord accompaniment (ballad style)
                tones = sorted(voice)
                upper = [tones[0] + 12 if tones[0] < 60 else tones[0], tones[1], tones[2]]
                if e == "outro" and last_bar:
                    self.notes("piano", synth.piano, bar, 0, [bn, bn + 12] + upper, self.bar_len * 1.6, 0.55, 0.9,
                               strum=0.035, reverb=0.45)
                else:
                    pattern = [bn, bn + 7, upper[0], upper[1], upper[2], upper[1], upper[0], bn + 7]
                    vel = 0.45 if e in ("intro", "break", "verse") else 0.6
                    for k, m in enumerate(pattern):
                        hold = self.beat * (2.0 - (k % 4) * 0.5)
                        self.notes("piano", synth.piano, bar, k * 0.5, [m], hold, vel + (0.1 if k % 4 == 0 else 0),
                                   0.8, reverb=0.45, pan_pos=-0.15 if m < 60 else 0.15)
                if e in ("verse", "build", "chorus", "hook", "outro"):
                    sv = {"verse": 0.35, "build": 0.55, "chorus": 0.7, "hook": 0.7, "outro": 0.4}[e]
                    if not (e == "verse" and i < s.bars // 2):
                        self.notes("strings", synth.strings, bar, 0, voice, self.bar_len * (1.5 if last_bar and e == "outro" else 1.0),
                                   sv, 0.55, reverb=0.45)
                if e in ("chorus", "hook"):
                    self.notes("cello", synth.strings, bar, 0, [bn], self.bar_len, 0.7, 0.5, reverb=0.35)
                    self.hit("kick", KS, bar, 0, 0.7, is_kick=True)
                    self.hit("kick", KS, bar, 2.5, 0.5, is_kick=True)
                    self.hit("snare", RIM, bar, 1, 0.5, reverb=0.3)
                    self.hit("snare", RIM, bar, 3, 0.5, reverb=0.3)
                    for k in range(8):
                        self.hit("hat", SH, bar, k * 0.5, 0.35 if k % 2 else 0.2, pan_pos=0.3)
            if s.name in ("chorus", "hook"):
                for (bar, beat, m, d) in self.melody_notes(g, s.bars, octave_shift=0, legato=1.0):
                    self.notes("melody", synth.piano, bar, beat, [m + 12], max(d, self.beat), 0.7, 0.85, reverb=0.45)
                    self.notes("bells", synth.bell, bar, beat, [m + 24], d, 0.5, 0.25, reverb=0.5)
            elif s.name in ("verse", "break"):
                for (bar, beat, m, d) in self.melody_notes(g, s.bars, legato=1.0):
                    self.notes("melody", synth.piano, bar, beat, [m + 12], max(d, self.beat), 0.55, 0.7, reverb=0.45)

    def _arrange_lofi(self):
        K, S, HC, RIM = synth.kick("lofi"), synth.snare("lofi"), synth.hat(False), synth.rim()
        prev = None
        for s, g in self._section_iter():
            for i in range(s.bars):
                bar = g + i
                ch = self.bars[bar]["chord"]
                voice = self.voicing(ch, prev, 55, 74)
                prev = voice
                bn = self.bass_note(ch, 36)
                e = s.name
                last_bar = i == s.bars - 1
                drums = e in ("verse", "chorus", "hook", "build") or (e == "outro" and not last_bar)
                if drums:
                    for b in (0, 1.75, 2.5):
                        self.hit("kick", K, bar, b, 0.9 if b == 0 else 0.7, is_kick=True, humanize=0.006)
                    self.hit("snare", S, bar, 1, 0.8, reverb=0.15, humanize=0.008)
                    self.hit("snare", S, bar, 3, 0.8, reverb=0.15, humanize=0.008)
                    if self.rng.random() < 0.4:
                        self.hit("snare", S, bar, 3.75, 0.25, humanize=0.008)
                    for k in range(8):
                        self.hit("hat", HC, bar, k * 0.5, float(self.rng.uniform(0.25, 0.45)) * (1.2 if k % 2 == 0 else 0.8),
                                 pan_pos=0.25, humanize=0.008)
                    if e in ("chorus", "hook"):
                        self.hit("rim", RIM, bar, 2.75, 0.3, pan_pos=-0.3)
                # Rhodes chords with anticipation
                if e == "outro" and last_bar:
                    self.notes("keys", synth.epiano, bar, 0, voice, self.bar_len * 1.5, 0.6, 0.9, strum=0.02,
                               reverb=0.35)
                else:
                    self.notes("keys", synth.epiano, bar, 0, voice, self.beat * 2.3, 0.6, 0.9, strum=0.012,
                               reverb=0.35)
                    self.notes("keys", synth.epiano, bar, 2.5, voice, self.beat * 1.4, 0.45, 0.8, strum=0.012,
                               reverb=0.35)
                if e != "intro":
                    self.notes("bass", lambda m, d, v: synth.bass(m, d, v, "upright"), bar, 0, [bn], self.beat * 1.6,
                               0.8, 1.0)
                    if not (e == "outro" and last_bar):
                        self.notes("bass", lambda m, d, v: synth.bass(m, d, v, "upright"), bar, 2.5, [bn + 7],
                                   self.beat * 1.0, 0.7, 0.9)
            if s.name in ("chorus", "hook"):
                for (bar, beat, m, d) in self.melody_notes(g, s.bars):
                    self.notes("lead", synth.bell, bar, beat, [m + 12], d, 0.55, 0.55, reverb=0.4, echo=0.25)

    # ---- mixdown -----------------------------------------------------------------------
    def _sidechain_env(self, depth: float) -> np.ndarray:
        env = np.ones(self.n, np.float32)
        if depth <= 0 or not self.kicks:
            return env
        rel = 0.16 if self.bpm > 110 else 0.22
        L = int(rel * 3 * SR)
        k = np.arange(L, dtype=np.float32)
        # duck amount: 4 ms ramp-down (no click) followed by an exponential release
        shape = np.minimum(1.0, k / (0.004 * SR)) * np.exp(-k / (rel * SR))
        for t in sorted(self.kicks):
            i = int(t * SR)
            if i >= self.n:
                continue
            j = min(self.n, i + L)
            duck = 1.0 - depth * shape[: j - i]
            env[i:j] = np.minimum(env[i:j], duck)
        return env

    def mix(self) -> np.ndarray:
        master = np.zeros((self.n, 2), np.float32)
        verb_bus = np.zeros((self.n, 2), np.float32)
        echo_bus = np.zeros((self.n, 2), np.float32)
        levels = {"kick": 1.0, "snare": 0.75, "clap": 0.7, "hat": 0.55, "tick": 0.5, "rim": 0.6, "perc": 0.8,
                  "bass": 0.85, "chords": 0.55, "pad": 0.45, "pluck": 0.5, "lead": 0.62, "counter": 0.45,
                  "strings": 0.6, "low": 0.55, "high": 0.45, "ostinato": 0.5, "piano": 0.8, "lead_pno": 0.55,
                  "melody": 0.75, "bells": 0.5, "cello": 0.55, "keys": 0.75, "fx": 0.75}
        levels.update(GENRE_LEVELS.get(self.genre, {}))
        for name, tr in self.tracks.items():
            if name in ("strings", "piano", "keys", "cello", "low", "melody", "chords") and not tr.hp:
                tr.hp = {"piano": 70, "keys": 110, "cello": 60, "low": 50}.get(name, 150)
            y = tr.render() * levels.get(name, 0.6)
            if tr.sidechain:
                y = y * self._sidechain_env(tr.sidechain)[:, None]
            master += y
            if tr.reverb:
                verb_bus += y * tr.reverb
            if tr.echo:
                echo_bus += y * tr.echo
        ir = make_reverb_ir(self.cfg["reverb"], damping=0.55, seed=int(self.rng.integers(1000)))
        master += convolve_reverb(highpass(verb_bus, 200, 2), ir) * 0.9
        if echo_bus.any():
            master += delay(echo_bus, self.beat * 0.75, 0.4, 4)
        # the classic "gap" right before a drop
        for a, b in self.gaps:
            i, j = int(a * SR), int(b * SR)
            ramp = np.linspace(1, 0.08, max(1, j - i), dtype=np.float32)
            master[i:j] *= ramp[:, None]
        master = highpass(master, 28, 2)
        if self.genre == "lofi":
            master = lowpass(master, 6500, 2)
            vin = synth.vinyl(self.n)
            master += np.stack([vin, vin * 0.9], axis=1) * 0.5
            master = soft_clip(master * 1.3, 1.2) / 1.3
        master = compress(master, -18, 2.0, 0.015, 0.25)
        master = normalize_loudness(master, -14.0, -1.2)
        master = fade(master, 0.01, 1.2)
        return master


def compose(genre: str, sections: list[Section], bpm: float, seed: int = 0) -> MusicResult:
    comp = Composer(genre, bpm, sections, seed)
    comp.arrange()
    audio = comp.mix()
    beat = comp.beat
    n_beats = comp.n_bars * 4
    beats = np.arange(n_beats + 1) * beat
    downbeats = np.arange(comp.n_bars + 1) * comp.bar_len
    bar_energy = [b["section"].energy for b in comp.bars]
    key = NOTE_NAMES[comp.key] + ("" if comp.cfg["mode"] == "major" else "m")
    return MusicResult(audio=audio, sr=SR, bpm=bpm, beats=beats, downbeats=downbeats, sections=sections,
                       duration=len(audio) / SR, genre=genre, key=key, bar_energy=bar_energy)


def pick_bpm(genre: str, rng: np.random.Generator, bpm_range: tuple | None = None) -> float:
    lo, hi = bpm_range or GENRES.get(genre, GENRES["pop"])["bpm"]
    return float(int(rng.integers(int(lo), int(hi) + 1)))
