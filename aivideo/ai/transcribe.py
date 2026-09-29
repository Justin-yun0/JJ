"""Speech-to-text with word timestamps (faster-whisper preferred, openai-whisper as fallback).

Both are optional: ``pip install faster-whisper``. Results are cached per file. Whisper is known
to hallucinate stock phrases on music-only audio, so low-confidence segments and those phrases
are filtered out.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile

import numpy as np

from .. import ffmpeg
from ..media import MediaItem
from ..utils import CACHE_DIR, file_fingerprint, log

_MODEL = None
_BACKEND = None
_BACKEND_ERROR = ""
_MODEL_FAILED_UNTIL = 0.0   # after a failed model download, skip speech recognition for a while
VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"

HALLUCINATIONS = [
    "시청해주셔서 감사합니다", "구독과 좋아요", "구독 좋아요", "자막 제공", "MBC 뉴스", "KBS 뉴스", "영상편집",
    "thanks for watching", "thank you for watching", "subtitles by", "please subscribe", "amara.org",
]


def _preload_windows_runtime() -> None:
    """faster-whisper's engine (ctranslate2.dll) needs the Microsoft C++ runtime (MSVCP140.dll), which many
    Windows PCs lack. The ``msvc-runtime`` package puts those DLLs inside the program's own Python folder;
    loading them by full path first lets Windows reuse them when ctranslate2.dll asks for them by name."""
    if sys.platform != "win32":
        return
    import ctypes

    dirs = [sys.prefix, os.path.join(sys.prefix, "Scripts"), sys.base_prefix, os.path.dirname(sys.executable)]
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
                 "vcomp140.dll"):
        for d in dirs:
            path = os.path.join(d, name)
            if os.path.exists(path):
                try:
                    ctypes.WinDLL(path)
                    break
                except OSError:
                    continue


def _explain_backend_error(exc: Exception) -> str:
    text = str(exc)
    if sys.platform == "win32" and ("ctranslate2" in text or ".dll" in text.lower()):
        return ("음성 인식 구성요소(ctranslate2)를 불러오지 못했습니다. Windows용 'Microsoft Visual C++ 재배포 패키지(x64)'를 "
                f"설치한 뒤 프로그램을 다시 켜 주세요: {VC_REDIST_URL}")
    return f"음성 인식 구성요소를 불러오지 못했습니다: {text[:200]}"


def backend() -> str | None:
    """Which speech-to-text engine is usable. Never raises: a broken optional install only disables
    spoken-word captions (the reason is kept in ``backend_error()``)."""
    global _BACKEND, _BACKEND_ERROR
    if _BACKEND is not None:
        return _BACKEND or None
    _BACKEND = ""
    try:
        _preload_windows_runtime()
    except Exception:  # pragma: no cover - best effort
        pass
    try:
        import faster_whisper  # noqa: F401

        _BACKEND = "faster_whisper"
    except ImportError:
        try:
            import whisper  # noqa: F401

            _BACKEND = "whisper"
        except Exception:
            _BACKEND = ""
    except Exception as exc:  # e.g. OSError: ctranslate2.dll (or one of its dependencies) not found
        _BACKEND_ERROR = _explain_backend_error(exc)
        log.warning("%s (음성 자막 없이 계속합니다)", _BACKEND_ERROR)
        _BACKEND = ""
    return _BACKEND or None


def backend_error() -> str:
    backend()
    return _BACKEND_ERROR


def _model(size: str):
    global _MODEL, _MODEL_FAILED_UNTIL
    if _MODEL is None:
        import time

        if time.time() < _MODEL_FAILED_UNTIL:
            raise RuntimeError("음성 인식 모델을 불러오지 못했습니다 (잠시 뒤 다시 시도)")
        try:
            if backend() == "faster_whisper":
                from faster_whisper import WhisperModel

                _MODEL = WhisperModel(size, device="auto", compute_type="int8",
                                      cpu_threads=max(1, min(8, (os.cpu_count() or 2))))
            else:
                import whisper

                _MODEL = whisper.load_model(size)
        except Exception:
            _MODEL_FAILED_UNTIL = time.time() + 600
            raise
    return _MODEL


def _cache_path(item: MediaItem, size: str, lang: str) -> str:
    key = f"{file_fingerprint(item.path)}|{size}|{lang}|v3"
    return str(CACHE_DIR / "transcripts" / (hashlib.sha1(key.encode()).hexdigest() + ".json"))


def _is_hallucination(text: str) -> bool:
    t = re.sub(r"[\s.!?,~]+", " ", text.lower()).strip()
    return any(h in t for h in HALLUCINATIONS) or len(t) < 1


def _likely_has_voice(audio: np.ndarray) -> bool:
    if not len(audio):
        return False
    x = audio[:, 0]
    rms = np.sqrt(np.mean(x ** 2) + 1e-12)
    return 20 * np.log10(rms + 1e-9) > -50


def transcribe_item(item: MediaItem, size: str = "small", lang: str | None = "ko") -> list[dict]:
    cache = _cache_path(item, size, lang or "auto")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            return json.load(fh)
    audio = ffmpeg.read_audio(item.path, sr=16000, channels=1)      # decoded once for the check and the model
    if not _likely_has_voice(audio):
        return []
    fd, wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        ffmpeg.write_wav(wav, audio, 16000)
        segs = []
        model = _model(size)
        if backend() == "faster_whisper":
            it, _info = model.transcribe(wav, language=lang or None, word_timestamps=True, vad_filter=True,
                                         beam_size=5, condition_on_previous_text=False)
            for s in it:
                if s.no_speech_prob > 0.6 or s.avg_logprob < -1.0 or _is_hallucination(s.text):
                    continue
                words = [{"start": float(w.start), "end": float(w.end), "word": w.word.strip()}
                         for w in (s.words or []) if w.word.strip()]
                segs.append({"start": float(s.start), "end": float(s.end), "text": s.text.strip(), "words": words})
        else:
            res = model.transcribe(wav, language=lang or None, word_timestamps=True, fp16=False,
                                   condition_on_previous_text=False)
            for s in res.get("segments", []):
                if s.get("no_speech_prob", 0) > 0.6 or s.get("avg_logprob", 0) < -1.0 or _is_hallucination(s["text"]):
                    continue
                words = [{"start": float(w["start"]), "end": float(w["end"]), "word": w["word"].strip()}
                         for w in s.get("words", []) if w["word"].strip()]
                segs.append({"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip(),
                             "words": words})
    finally:
        try:
            os.remove(wav)
        except OSError:
            pass
    try:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump(segs, fh, ensure_ascii=False)
    except OSError:
        pass
    return segs


def transcribe_items(items: list[MediaItem], size: str = "small", lang: str | None = "ko", progress=None) -> int:
    """Fill ``item.speech`` for videos with audio. Returns the number of videos with speech."""
    vids = [i for i in items if i.kind == "video" and i.has_audio]
    if not vids or backend() is None:
        return 0
    found = 0
    for k, item in enumerate(vids):
        if progress:
            progress(k / len(vids), f"음성 인식 중 {k + 1}/{len(vids)}: {item.name}")
        try:
            item.speech = transcribe_item(item, size, lang)
        except Exception as exc:
            log.warning("음성 인식 실패 %s: %s", item.name, exc)
            item.speech = []
        spoken = sum(s["end"] - s["start"] for s in item.speech)
        item.speech_ratio = spoken / max(0.1, item.duration)
        if item.speech_ratio >= 0.2:
            found += 1
    return found
