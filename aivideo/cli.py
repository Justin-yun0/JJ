"""Command line interface.

    python -m aivideo make ./사진폴더 -o 결과.mp4 --style vlog -r "잔잔하게 3분, 날짜별 챕터"
    python -m aivideo web                 # 드래그&드롭 웹 화면
    python -m aivideo youtube "제주도 여행"  # 유튜브 인기 영상 학습 결과 보기 (--set-key 로 키 저장)
    python -m aivideo music -o song.wav --genre piano --duration 60
    python -m aivideo learn 참고영상1.mp4 참고영상2.mp4 -o mystyle.json
    python -m aivideo styles
    python -m aivideo doctor
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from . import __version__

SUBCOMMANDS = {"make", "web", "youtube", "music", "learn", "styles", "doctor"}


def _bar(p: float, stage: str, msg: str, start=[time.time()]):
    width = 30
    fill = int(width * p)
    elapsed = time.time() - start[0]
    line = f"\r[{'#' * fill}{'.' * (width - fill)}] {p * 100:5.1f}%  {msg[:60]:<60} {elapsed:5.0f}s"
    sys.stdout.write(line)
    sys.stdout.flush()
    if p >= 1.0:
        sys.stdout.write("\n")


def cmd_make(a) -> int:
    from .config import Settings
    from .pipeline import create_video

    out = a.output or str(Path(a.inputs[0]).expanduser().resolve().with_suffix("").name + "_AI편집.mp4")
    s = Settings(
        inputs=a.inputs, output=out, style=a.style, aspect=a.aspect, fps=a.fps, quality=a.quality,
        duration=a.duration, title=a.title, subtitle=a.subtitle, outro_text=a.outro, music=a.music,
        music_genre=a.genre, music_volume=a.music_volume, original_audio=a.original_audio, captions=a.captions,
        intro=not a.no_intro, outro=not a.no_outro, sfx=not a.no_sfx, thumbnail=not a.no_thumbnail, order=a.order,
        lang=a.lang, seed=a.seed, workers=a.workers, use_llm=not a.no_ai, transcribe=not a.no_transcribe,
        whisper_model=a.whisper_model, keep_temp=a.keep_temp, verbose=a.verbose, quiet=not a.verbose,
        request=a.request or "", youtube=not a.no_youtube, youtube_topic=a.topic or "",
        intro_style=a.intro_style, hook=a.hook, chapters=a.chapters, chapter_style=a.chapter_style,
        chapter_names=[x.strip() for x in (a.chapter_names or "").split(",") if x.strip()],
        transition_style=a.transition, caption_style=a.caption_style, caption_size=a.caption_size, look=a.look,
        pace=a.pace, focus=a.focus, outro_style=a.outro_style, endscreen=a.endscreen, music_change=a.music_change,
        letterbox=a.letterbox, grain=a.grain, date_stamp=a.date_stamp, collage=a.collage, timelapse=a.timelapse,
        slow_motion=a.slow_motion,
    )
    if a.claude_model:
        s.llm_model = a.claude_model
    res = create_video(s, None if a.verbose else _bar)
    print()
    if res.request.get("notes"):
        print("  요청 반영   : " + " / ".join(res.request["notes"]))
    if res.request.get("unknown"):
        print("  반영 못 한 요청: " + " / ".join(res.request["unknown"]))
    print(f"  영상        : {res.video}  ({res.duration:.1f}초, {res.stats.get('resolution')})")
    print(f"  제목        : {res.title}   (스타일: {res.style}, 음악: {res.music}, AI: {res.plan_source})")
    for n in res.notes:
        print(f"  편집 메모   : {n}")
    if res.learned:
        print("  유튜브 학습 : " + res.learned[0])
    if res.srt:
        print(f"  자막(SRT)   : {res.srt}")
    for k, t in enumerate(res.thumbnails or ([res.thumbnail] if res.thumbnail else []), 1):
        print(f"  썸네일 {k}    : {t}")
    print(f"  유튜브 정보 : {res.youtube}")
    return 0


def cmd_youtube(a) -> int:
    from .userconfig import ENV_PATH, get_key, mask, set_key

    if a.set_key is not None:
        set_key("YOUTUBE_API_KEY", a.set_key)
        print(f"유튜브 API 키를 저장했습니다 ({mask(a.set_key)}) -> {ENV_PATH}" if a.set_key else "유튜브 API 키를 지웠습니다.")
        if not a.topic and not a.check:
            return 0
    key = get_key("YOUTUBE_API_KEY")
    if not key:
        print("유튜브 API 키가 없습니다: python -m aivideo youtube --set-key <키>")
        return 1
    from .youtube.api import YouTubeAPI, quota_used

    if a.check:
        ok, msg = YouTubeAPI(key).check()
        print(("[OK] " if ok else "[!!] ") + msg + f"  (오늘 사용량 약 {quota_used()}/10000)")
        if not a.topic:
            return 0 if ok else 1
    from .youtube.profile import learn

    prof = learn(a.topic or "", key, a.lang, a.style or "", use_cache=not a.refresh,
                 progress=lambda p, m: print(f"  {m}"))
    print()
    for line in prof.summary():
        print(f"- {line}")
    print("\n인기 영상 예시:")
    for ex in prof.examples[:8]:
        print(f"  {ex['views']:>12,}회  {int(ex['duration'] // 60):>2}분  {ex['title'][:60]}")
    print(f"\n오늘 유튜브 API 사용량 약 {quota_used()}/10000")
    return 0


def cmd_web(a) -> int:
    from .web.app import run

    run(host=a.host, port=a.port, open_browser=not a.no_browser)
    return 0


def cmd_music(a) -> int:
    import numpy as np

    from . import ffmpeg
    from .audio.composer import compose, pick_bpm, plan_sections

    rng = np.random.default_rng(a.seed)
    bpm = a.bpm or pick_bpm(a.genre, rng)
    secs = plan_sections(a.duration, bpm, 0, 2, 2)
    m = compose(a.genre, secs, bpm, seed=int(rng.integers(1 << 30)))
    out = a.output
    if out.lower().endswith(".wav"):
        ffmpeg.write_wav(out, m.audio)
    else:
        tmp = out + ".tmp.wav"
        ffmpeg.write_wav(tmp, m.audio)
        ffmpeg.run(["-v", "error", "-y", "-i", tmp, "-b:a", "256k", out])
        os.remove(tmp)
    print(f"{out}: {a.genre}, {bpm:.0f} BPM, 키 {m.key}, {m.duration:.1f}초, 구성 " +
          " / ".join(f"{s.name}({s.bars})" for s in secs))
    return 0


def cmd_learn(a) -> int:
    from .learn import learn_style

    path = learn_style(a.references, a.output, base=a.base, name=a.name)
    print(f"학습된 스타일 저장: {path}\n사용: python -m aivideo make <폴더> --style {path}")
    return 0


def cmd_styles(a) -> int:
    from .styles import list_styles

    from .styles import CAPTION_PRESETS, CHAPTER_STYLES, INTRO_STYLES, LOOKS, OUTRO_STYLES, TRANSITION_SETS

    for st in list_styles():
        print(f"{st.name:<10} {st.label}\n           {st.description}\n           평균 컷 {st.avg_shot}초 · 음악 {st.music_genre} "
              f"{st.bpm[0]}-{st.bpm[1]}BPM · 인트로 {st.intro} · 챕터 {st.chapter_style} · 기본 비율 {st.default_aspect}\n")
    for title, reg in (("인트로 (--intro-style)", INTRO_STYLES), ("중간 넘김 (--chapter-style)", CHAPTER_STYLES),
                       ("자막 (--caption-style)", {k: v[:2] for k, v in CAPTION_PRESETS.items()}),
                       ("색감 (--look)", {k: v[:2] for k, v in LOOKS.items()}),
                       ("전환 (--transition)", {k: (v["label"], v["description"]) for k, v in TRANSITION_SETS.items()}),
                       ("엔딩 (--outro-style)", OUTRO_STYLES)):
        print(title)
        for k, (label, desc) in reg.items():
            print(f"  {k:<12} {label} - {desc}")
        print()
    return 0


def cmd_doctor(a) -> int:
    from . import ffmpeg
    from .ai import claude, transcribe
    from .analysis import FaceDetector
    from .media import HEIF
    from .render.text import font_path

    ok = True
    try:
        exe = ffmpeg.ffmpeg_exe()
        print(f"[OK] ffmpeg: {exe}")
    except Exception as exc:
        ok = False
        print(f"[!!] ffmpeg 없음: {exc}")
    try:
        print(f"[OK] 한글 폰트: {font_path('blackhan', '가')}")
    except Exception as exc:
        ok = False
        print(f"[!!] 폰트: {exc}")
    print(f"[{'OK' if FaceDetector.available() else '--'}] 얼굴 인식 (YuNet)")
    print(f"[{'OK' if HEIF else '--'}] 아이폰 HEIC 사진 (pillow-heif)")
    b = transcribe.backend()
    print(f"[{'OK' if b else '--'}] 음성 자막 (Whisper): "
          f"{b or transcribe.backend_error() or '미설치 - pip install faster-whisper'}")
    print(f"[{'OK' if claude.available() else '--'}] Claude AI 연출: "
          f"{'사용 가능' if claude.available() else 'ANTHROPIC_API_KEY 미설정 (오프라인 AI로 동작)'}")
    from .userconfig import get_key, mask
    from .youtube.api import quota_used

    yt = get_key("YOUTUBE_API_KEY")
    print(f"[{'OK' if yt else '--'}] 유튜브 학습: " + (f"키 {mask(yt)} · 오늘 사용량 약 {quota_used()}/10000 "
                                                     "(확인: python -m aivideo youtube --check)" if yt else
                                                     "키 없음 - python -m aivideo youtube --set-key <키> 또는 웹 화면 [설정]"))
    try:
        from .config import QUALITY

        cpu = os.cpu_count() or 2
        sessions = max(1, min(6, cpu - 1)) if cpu >= 3 else 1
        enc = ffmpeg.pick_encoder(QUALITY["standard"], 1920, 1080, 30, sessions)
        gpu = enc.get("codec") != "libx264"
        print(f"[{'OK' if gpu else '--'}] 그래픽카드 인코딩: " + (enc["codec"] if gpu else "사용 안 함 (CPU x264로 인코딩)"))
    except Exception as exc:
        print(f"[--] 그래픽카드 인코딩 확인 실패: {exc}")
    print(f"CPU {os.cpu_count()}코어 · 버전 {__version__}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    from .styles import CAPTION_PRESETS, CHAPTER_STYLES, INTRO_STYLES, LOOKS, OUTRO_STYLES, TRANSITION_SETS

    p = argparse.ArgumentParser(prog="aivideo", description="JJ AI 영상 편집기 - 사진/영상을 넣으면 AI가 편집합니다.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd")

    m = sub.add_parser("make", help="영상 만들기")
    m.add_argument("inputs", nargs="+", help="사진/영상 파일 또는 폴더 (폴더 안의 음악 파일은 배경음악으로 사용)")
    m.add_argument("-o", "--output", help="출력 mp4 경로")
    m.add_argument("-r", "--request", help="요청사항 (예: \"잔잔하게 3분, 인트로는 시네마틱, 자막 크게, 날짜별 챕터\")")
    m.add_argument("-s", "--style", default="auto",
                   help="auto|vlog|daily|travel|food|routine|camcorder|viral|cinematic|memories|shorts|lofi|스타일.json")
    m.add_argument("-a", "--aspect", default="auto", help="auto|16:9|9:16|1:1|4:5")
    m.add_argument("-d", "--duration", type=float, help="목표 길이(초). 생략하면 자동")
    m.add_argument("-t", "--title", help="제목 (생략하면 AI가 작성)")
    m.add_argument("--subtitle", help="부제목")
    m.add_argument("--outro", help="마지막 문구")
    m.add_argument("-m", "--music", default="auto", help="auto(AI 작곡)|none|음악파일경로")
    m.add_argument("-g", "--genre", help="AI 작곡 장르: edm|pop|acoustic|cinematic|piano|lofi")
    m.add_argument("--music-volume", type=float, default=1.0)
    m.add_argument("--original-audio", type=float, help="영상 원본 소리 크기 0~1 (기본 자동)")
    m.add_argument("-c", "--captions", default="auto", help="auto|speech|story|off")
    m.add_argument("-q", "--quality", default="standard", help="draft|standard|high")
    m.add_argument("--fps", type=int, default=30)
    m.add_argument("--order", default="auto", help="auto|time|name|shuffle")
    m.add_argument("--lang", default="ko", help="ko|en")
    m.add_argument("--seed", type=int)
    m.add_argument("--workers", type=int, default=0)
    m.add_argument("--no-intro", action="store_true")
    m.add_argument("--no-outro", action="store_true")
    m.add_argument("--no-sfx", action="store_true")
    m.add_argument("--no-thumbnail", action="store_true")
    m.add_argument("--no-ai", action="store_true", help="Claude를 사용하지 않음 (오프라인 AI)")
    m.add_argument("--no-transcribe", action="store_true", help="음성 인식 끄기")
    m.add_argument("--whisper-model", default=os.environ.get("AIVIDEO_WHISPER_MODEL", "small"))
    m.add_argument("--claude-model")
    o = m.add_argument_group("연출 선택 (생략하면 스타일/요청사항/AI가 결정)")
    o.add_argument("--intro-style", default="auto", help="auto|none|" + "|".join(INTRO_STYLES))
    o.add_argument("--hook", default="auto", choices=["auto", "on", "off"], help="하이라이트 오프닝")
    o.add_argument("--chapters", default="auto", help="auto|day|time|scene|folder|off")
    o.add_argument("--chapter-style", default="auto", help="auto|" + "|".join(CHAPTER_STYLES))
    o.add_argument("--chapter-names", help="챕터 이름 (쉼표로 구분)")
    o.add_argument("--transition", default="auto", help="auto|" + "|".join(TRANSITION_SETS))
    o.add_argument("--caption-style", default="auto", help="auto|" + "|".join(CAPTION_PRESETS))
    o.add_argument("--caption-size", type=float, default=1.0, help="자막 크기 배율 (0.6~1.6)")
    o.add_argument("--look", default="auto", help="색감: auto|" + "|".join(LOOKS))
    o.add_argument("--pace", type=float, default=1.0, help="편집 템포 (0.75 느리게 ~ 1.3 빠르게)")
    o.add_argument("--focus", default="auto", choices=["auto", "people", "scenery"])
    o.add_argument("--outro-style", default="auto", help="auto|" + "|".join(OUTRO_STYLES))
    o.add_argument("--endscreen", type=float, default=0.0, help="유튜브 최종 화면용 마지막 여유 시간(초)")
    o.add_argument("--music-change", default="auto", choices=["auto", "single", "chapter"])
    for flag in ("letterbox", "grain", "date-stamp", "collage", "timelapse", "slow-motion"):
        o.add_argument(f"--{flag}", action=argparse.BooleanOptionalAction, default=None)
    o.add_argument("--no-youtube", action="store_true", help="유튜브 학습을 쓰지 않음")
    o.add_argument("--topic", help="유튜브 학습 주제 (예: 제주도 여행)")
    m.add_argument("--keep-temp", action="store_true")
    m.add_argument("-v", "--verbose", action="store_true")
    m.set_defaults(func=cmd_make)

    w = sub.add_parser("web", help="웹 화면 실행 (드래그&드롭)")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=7860)
    w.add_argument("--no-browser", action="store_true")
    w.set_defaults(func=cmd_web)

    yt = sub.add_parser("youtube", help="유튜브 인기 영상 학습 / API 키 설정")
    yt.add_argument("topic", nargs="?", help="주제 (예: 제주도 여행). 생략하면 스타일 기본 주제")
    yt.add_argument("--set-key", help="유튜브 API 키 저장 (빈 값이면 삭제)")
    yt.add_argument("--check", action="store_true", help="키가 동작하는지 확인")
    yt.add_argument("--style", help="스타일 (기본 주제 선택용)")
    yt.add_argument("--lang", default="ko")
    yt.add_argument("--refresh", action="store_true", help="저장된 결과 대신 새로 분석")
    yt.set_defaults(func=cmd_youtube)

    mu = sub.add_parser("music", help="AI 배경음악만 작곡")
    mu.add_argument("-o", "--output", default="ai_music.wav")
    mu.add_argument("-g", "--genre", default="pop", help="edm|pop|acoustic|cinematic|piano|lofi")
    mu.add_argument("-d", "--duration", type=float, default=60)
    mu.add_argument("--bpm", type=float)
    mu.add_argument("--seed", type=int)
    mu.set_defaults(func=cmd_music)

    le = sub.add_parser("learn", help="참고 영상에서 편집 스타일 학습")
    le.add_argument("references", nargs="+", help="참고할 영상 파일/폴더")
    le.add_argument("-o", "--output", default="learned_style.json")
    le.add_argument("--base", help="기반 스타일 (생략 시 자동 선택)")
    le.add_argument("--name", help="스타일 이름")
    le.set_defaults(func=cmd_learn)

    sub.add_parser("styles", help="스타일 목록").set_defaults(func=cmd_styles)
    sub.add_parser("doctor", help="설치 상태 점검").set_defaults(func=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    from .userconfig import load_env

    load_env()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in SUBCOMMANDS and not argv[0].startswith("-") and Path(argv[0]).exists():
        argv = ["make"] + argv
    if not argv:
        argv = ["web"]
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\n중단되었습니다.")
        return 130
    except Exception as exc:
        if getattr(args, "verbose", False):
            raise
        print(f"\n오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
