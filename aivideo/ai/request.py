"""Natural-language requests ("요청사항") -> concrete edit settings.

    "제주도 가족여행 브이로그. 잔잔하고 따뜻한 느낌으로 5분 정도, 인트로는 시네마틱하게,
     자막은 크게, 날짜별로 챕터 나눠줘. 마지막엔 '또 만나요' 문구."

becomes ``{"style": "travel", "pace": 0.8, "look": "warm", "duration": 300, "intro_style": "cinematic",
"caption_size": 1.3, "chapters": "day", "outro_text": "또 만나요", ...}`` plus a readable list of what
was understood (shown live in the request panel) and the phrases that could not be applied.

The rule-based parser works offline; when a Claude API key is configured, Claude re-reads the
request with the same option catalogue and fills in anything the rules missed.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..styles import (CAPTION_PRESETS, CHAPTER_MODES, CHAPTER_STYLES, INTRO_STYLES, LOOKS, MAX_DURATION, OUTRO_STYLES,
                      STYLE_NAMES, TRANSITION_SETS, get_style)

GENRE_LABELS = {"edm": "EDM", "pop": "팝", "acoustic": "어쿠스틱", "cinematic": "시네마틱", "piano": "피아노",
                "lofi": "로파이"}


@dataclass
class Interpretation:
    settings: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)       # what was understood, in plain Korean
    unknown: list = field(default_factory=list)     # phrases that could not be applied
    topic: str = ""                                 # "제주도 가족여행" - for YouTube learning and titles
    source: str = "rules"

    def to_dict(self) -> dict:
        return {"settings": self.settings, "notes": self.notes, "unknown": self.unknown, "topic": self.topic,
                "source": self.source}


NEG = r"(?:없이|없게|없는|없었|없어|없음|빼고|빼줘|빼|제외|말고|안\s*넣|넣지\s*마|필요\s*없|하지\s*마|off|끄고|꺼|no\b|without)"

# (pattern, value) tables; first match wins inside a table
STYLE_WORDS = [
    (r"쇼츠|shorts|릴스|reels|틱톡|tiktok", "shorts"),
    (r"캠코더|y2k|디카\b|디지털\s*카메라|캠코더\s*감성", "camcorder"),
    (r"루틴|갓생|모닝\s*루틴|공부\s*(?:브이로그|기록)|스터디|운동\s*(?:기록|브이로그)|routine|study\s*with", "routine"),
    (r"카페|맛집|먹방|음식|디저트|베이커리|빵집|요리|food|cafe|mukbang", "food"),
    (r"여행|trip|travel|해외|투어|관광|휴가|배낭", "travel"),
    (r"예능|웃기|웃긴|재밌|재미있|챌린지|바이럴|유머|funny|meme", "viral"),
    (r"추억|가족\s*(?:영상|앨범)|웨딩|결혼|돌잔치|아기|육아|부모님|생일\s*축하|기념일|memories|wedding", "memories"),
    (r"시네마틱|영화\s*같|영화처럼|cinematic|film\s*look", "cinematic"),
    (r"로파이\s*감성|lofi\s*vlog", "lofi"),
    (r"일상|데일리|하루\s*기록|자취|a\s*day\s*in|daily|집콕", "daily"),
    (r"브이로그|vlog", "vlog"),
]
INTRO_WORDS = [
    (r"몽타주|하이라이트|포토\s*덤프|빠르게\s*넘어가|photo\s*dump|montage", "montage"),
    (r"미니멀|심플|깔끔|minimal", "minimal"),
    (r"손글씨|손\s*글씨|handwrit", "handwriting"),
    (r"매거진|잡지|magazine", "magazine"),
    (r"커튼|열리|split", "split"),
    (r"필름|film", "film"),
    (r"캠코더|camcorder|rec\b", "camcorder"),
    (r"임팩트|쾅|강렬|impact", "impact"),
    (r"타자기|타이핑|typewriter|typing", "typewriter"),
    (r"화이트|하얗|soft", "soft"),
    (r"시네마틱|영화|cinematic", "cinematic"),
    (r"팝|pop|형광펜", "pop"),
]
CAPTION_WORDS = [
    (r"예능|바이럴|variety", "variety"),
    (r"손글씨|손\s*글씨|handwrit", "handwriting"),
    (r"박스|배경\s*(?:있는|깔린|넣은)|box", "box"),
    (r"영화|명조|cinema", "cinema"),
    (r"말풍선|스티커|bubble", "bubble"),
    (r"타자기|타이핑|typewriter", "typewriter"),
    (r"네온|빛나|neon|glow", "neon"),
    (r"미니멀|심플|깔끔|작고\s*깔끔|minimal|clean", "minimal"),
]
LOOK_WORDS = [
    (r"흑백|모노|black\s*and\s*white|b&w|mono", "mono"),
    (r"캠코더|camcorder|vhs", "camcorder"),
    (r"후지|fuji", "fuji"),
    (r"필름|포트라|아날로그|film|portra|analog", "film"),
    (r"빈티지|레트로|옛날|vintage|retro", "vintage"),
    (r"파스텔|화사|뽀얗|밝고\s*부드|pastel", "pastel"),
    (r"청량|시원한|쿨톤|파란\s*톤|푸른\s*톤|cool", "cool"),
    (r"무디|어둡|다크|틸\s*오렌지|moody|dark", "moody"),
    (r"쨍|선명|비비드|진하게|채도\s*높|vivid", "vivid"),
    (r"따뜻|웜톤|포근|노을\s*색|warm", "warm"),
    (r"자연스럽|원본\s*(?:색|그대로)|보정\s*(?:없이|최소)|natural", "natural"),
]
TRANSITION_WORDS = [
    (r"글리치|glitch", "glitch"),
    (r"필름|빛\s*번짐|라이트\s*릭|film|light\s*leak", "film"),
    (r"다양|여러\s*가지|골고루|mixed|various", "mixed"),
    (r"역동|화려|다이나믹|휙휙|빠른\s*전환|dynamic", "dynamic"),
    (r"부드럽|자연스럽|디졸브|페이드|smooth|dissolve", "smooth"),
    (r"컷\s*(?:위주|편집)|깔끔|심플|최소|cut", "cut"),
]
CHAPTER_STYLE_WORDS = [
    (r"넘버링|번호|숫자|number", "number"),
    (r"예능|컬러|bold", "bold"),
    (r"스탬프|캠코더|stamp", "stamp"),
    (r"필름|film", "film"),
    (r"미니멀|심플|minimal", "minimal"),
    (r"하단|자막\s*바|lower", "lowerthird"),
    (r"카드|타이틀|card", "card"),
]
CHAPTER_MODE_WORDS = [
    (r"날짜별|일차|하루\s*단위|day\s*\d?|날짜\s*마다", "day"),
    (r"시간대|아침.*저녁|시간\s*별|time\s*of\s*day", "time"),
    (r"장소별|장면별|장소\s*마다|scene|place", "scene"),
    (r"폴더별|폴더\s*이름|folder", "folder"),
]
GENRE_WORDS = [
    (r"로파이|lo-?fi|힙합|hip\s*hop|재즈|jazz|칠|chill", "lofi"),
    (r"피아노|발라드|piano|ballad", "piano"),
    (r"어쿠스틱|통기타|기타|우쿨렐레|acoustic|guitar", "acoustic"),
    (r"edm|일렉|클럽|하우스|electro|dance", "edm"),
    (r"시네마틱|웅장|오케스트라|영화\s*음악|epic|orchestra", "cinematic"),
    (r"케이팝|k-?pop|팝|pop|밝은\s*노래|경쾌한\s*노래", "pop"),
]
OUTRO_WORDS = [
    (r"구독|좋아요|알림|subscribe", "subscribe"),
    (r"다음\s*편|to\s*be\s*continued|계속", "continue"),
    (r"간단|짧게\s*끝|심플|끝\b", "simple"),
    (r"감사|고마", "thanks"),
]

CTX = {
    "intro": r"인트로|오프닝|타이틀\s*화면|제목\s*화면|시작\s*부분|처음\s*부분|intro|opening",
    "caption": r"자막|글씨|글자|텍스트|caption|subtitle|font",
    "chapter": r"챕터|중간\s*넘김|넘김|구간|파트|chapter|part\b",
    "transition": r"전환|트랜지션|장면\s*넘어|넘어가는\s*효과|transition",
    "music": r"음악|노래|bgm|브금|배경음|곡|music|song",
    "color": r"색감|색깔|색|톤|필터|보정|컬러|color|colour|grade|look",
    "ending": r"엔딩|아웃트로|마무리|끝\s*부분|마지막\s*(?:화면|부분|장면)|ending|outro",
}
FILLER = re.compile(r"^(?:해\s*줘|해\s*주세요|만들어\s*줘|만들어\s*주세요|부탁(?:해|드려요)?|please|해줘요|좀|느낌으로|"
                    r"영상|으로|로|해|요|정도|주세요|줘)$")
TOPIC_NOUNS = (r"여행|가족여행|브이로그|vlog|일상|먹방|맛집|카페\s*투어|카페|데이트|캠핑|글램핑|결혼식|웨딩|돌잔치|생일|"
               r"졸업식|졸업|운동|루틴|공부|요리|육아|등산|바다|휴가|출장|파티|콘서트|전시|축제|여름|겨울|봄|가을|주말|"
               r"고양이|강아지|반려견|반려묘|댕댕이|냥이|trip|travel|vlog|wedding|camping|cafe")
OPTION_VOCAB = (r"현장음|원본|소리|음악|노래|자막|인트로|엔딩|색감|필름|감성|캠코더|잔잔|신나|예능|시네마틱|흑백|"
                r"레터박스|쇼츠|세로|가로|느낌|스타일")
TOPIC_DROP = re.compile(r"^(?:이번|우리|나의|내|저의|제|그냥|잔잔한|잔잔하고|신나는|감성|감성적인|예쁜|멋진|귀여운|"
                        r"따뜻한|짧은|긴|좋은|최고의|완벽한|행복한|즐거운|평범한|소소한)$")


def _first(table, text: str):
    for pat, val in table:
        if re.search(pat, text, re.I):
            return val
    return None


def _neg(text: str, kw: str | None = None, window: int = 14) -> bool:
    """Negation that belongs to a keyword: Korean puts it right after the noun ("음악 없이", "자막은 빼줘")."""
    if kw is None:
        return re.search(NEG, text, re.I) is not None
    for m in re.finditer(kw, text, re.I):
        after = text[m.end(): m.end() + window]
        before = text[max(0, m.start() - 8): m.start()]
        if re.search(NEG, after, re.I) or re.search(r"(?:no|without|없는)\s*$", before, re.I):
            return True
    return False


def _clauses(text: str) -> list[str]:
    parts = re.split(r"[,.\n;!?·/]+|\s그리고\s|\s하고\s|\s또\s|\s+and\s+", text)
    return [p.strip() for p in parts if p and p.strip()]


def _quoted(text: str) -> str | None:
    m = re.search(r"[\"'“‘「『《]([^\"'”’」』》]{1,60})[\"'”’」』》]", text)
    return m.group(1).strip() if m else None


def _duration(text: str) -> float | None:
    t = text.replace(" ", "")
    m = re.search(r"(\d+(?:\.\d+)?)분(\d+)초", t)
    if m:
        return float(m.group(1)) * 60 + float(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)분(?:반)?", t)
    if m:
        extra = 30.0 if re.search(r"\d분반", t) else 0.0
        return float(m.group(1)) * 60 + extra
    m = re.search(r"(\d+)초", t)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:min|minutes|minute|mins)\b", text, re.I)
    if m:
        return float(m.group(1)) * 60
    m = re.search(r"(\d+)\s*(?:sec|secs|seconds|second|s)\b", text, re.I)
    if m:
        return float(m.group(1))
    if re.search(r"최대한\s*길게|최대\s*길이|10분\s*꽉|가장\s*길게", text):
        return MAX_DURATION
    return None


def topic_of(text: str) -> str:
    """The subject of the video ("제주도 가족여행"), used for YouTube search and as a title idea."""
    m = re.search(r"((?:[가-힣A-Za-z0-9]+\s*){0,3}?(?:" + TOPIC_NOUNS + r")(?:\s*(?:브이로그|vlog))?)", text, re.I)
    if not m:
        return ""
    words = [w for w in m.group(1).split()
             if not TOPIC_DROP.match(w) and not re.search(r"\d", w)
             and not re.search(r"(?:서|고|게|며|면|해서|하게|하고|짜리|없이|살려|같이|처럼|a|an|the|my|our)$", w, re.I)
             and w.lower() not in ("a", "an", "the", "my", "our", "relaxing", "fun", "cute", "simple")]
    words = [w for w in words if not re.search(OPTION_VOCAB, w, re.I) or re.fullmatch(TOPIC_NOUNS, w, re.I)]
    return " ".join(words).strip()[:30]


def parse_request(text: str, lang: str = "ko") -> Interpretation:
    out = Interpretation()
    text = (text or "").strip()
    if not text:
        return out
    s: dict = {}
    whole = text
    # --- whole-text facts
    d = None
    for clause in _clauses(whole):
        if re.search(r"엔드\s*스크린|최종\s*화면|인트로|오프닝|엔딩|챕터|자막|컷|씩|마다|end\s*screen|intro|each|per\b",
                     clause, re.I):
            continue
        d = _duration(clause)
        if d:
            break
    per = re.search(r"(\d+(?:\.\d+)?)\s*초\s*(?:씩|마다)", whole)
    if per:
        sec = float(per.group(1))
        s["pace"] = 1.3 if sec <= 1.6 else 0.75 if sec >= 3.5 else 1.0
    if d:
        s["duration"] = float(min(MAX_DURATION, max(5.0, d)))
    elif re.search(r"짧게|짧은\s*영상|짧막|간단히\s*만들|short\b", whole, re.I) and not re.search(r"컷|자막|인트로|엔딩", whole):
        s["duration"] = 45.0
    elif re.search(r"길게\s*(?:만들|해|편집)|긴\s*영상|long\s*video", whole, re.I):
        s["duration"] = 300.0
    if re.search(r"세로|쇼츠|shorts|릴스|reels|틱톡|tiktok|9\s*:\s*16", whole, re.I):
        s["aspect"] = "9:16"
    elif re.search(r"정사각|스퀘어|1\s*:\s*1|square", whole, re.I):
        s["aspect"] = "1:1"
    elif re.search(r"인스타\s*피드|4\s*:\s*5|인스타그램\s*피드", whole, re.I):
        s["aspect"] = "4:5"
    elif re.search(r"가로|16\s*:\s*9|와이드|유튜브\s*용|landscape", whole, re.I):
        s["aspect"] = "16:9"
    style = _first(STYLE_WORDS, whole)
    if style == "shorts" and s.get("aspect") == "9:16":
        # "쇼츠용 여행 영상" -> vertical + travel pacing; plain "쇼츠" -> the shorts preset
        other = _first([w for w in STYLE_WORDS if w[1] not in ("shorts", "vlog")], whole)
        style = other or "shorts"
    if style:
        s["style"] = style
    out.topic = topic_of(whole)

    name_bits: set = set()
    m = re.search(r"(?:챕터|파트)\s*(?:이름|제목)?\s*(?:은|는|:|=)\s*([^\n]+)", text)
    if m:
        raw = re.split(r"[,、/]|\s→\s|->|\s\d+[.)]\s", " " + m.group(1))
        names = []
        for n in raw:
            n = re.sub(r"^\s*\d+\s*[.)]\s*", "", n).strip(" '\"“”.")
            n = re.sub(r"(?:으로|로)?\s*(?:해\s*줘|해|나눠\s*줘|나눠|순서)?$", "", n).strip()
            if 0 < len(n) <= 20:
                names.append(n)
        if len(names) >= 2:
            s["chapter_names"] = names[:12]
            name_bits = {x for n in names for x in (n, n.split()[0])}
    unknown = []
    for clause in _clauses(text):
        bare = re.sub(r"^\s*\d+\s*[.)]?\s*", "", clause).strip()
        if re.fullmatch(r"\d+", clause.strip()) or any(bare and (bare == b or (b in bare and len(bare) <= len(b) + 6))
                                                         for b in name_bits if len(b) >= 2):
            continue
        hit = False
        ctx = {k for k, pat in CTX.items() if re.search(pat, clause, re.I)}
        # title / subtitle / ending text in quotes or after a colon
        if re.search(r"제목|타이틀|title", clause, re.I) and "intro" not in ctx or re.search(r"제목\s*(?:은|:|을|는)", clause):
            q = _quoted(clause)
            if not q:
                m = re.search(r"(?:제목|title)\s*(?:은|는|을|:|=)\s*(.+?)(?:\s*(?:으로|로|라고|이라고)\s*(?:해|해줘|지어|부탁|하고|$)|$)",
                              clause, re.I)
                q = m.group(1).strip() if m else None
            if q:
                s["title"] = q[:40]
                hit = True
        if re.search(r"부제|서브\s*타이틀|subtitle", clause, re.I) and "caption" not in ctx - {"caption"}:
            q = _quoted(clause)
            if q:
                s["subtitle"] = q[:40]
                hit = True
        if "ending" in ctx or re.search(r"마지막\s*(?:에|엔|문구)|끝에|엔딩\s*문구", clause):
            q = _quoted(clause)
            if q:
                s["outro_text"] = q[:40]
                hit = True
        # --- intro
        if "intro" in ctx:
            if _neg(clause, CTX["intro"]):
                s["intro"] = False
                s["intro_style"] = "none"
            else:
                v = _first(INTRO_WORDS, clause)
                if v:
                    s["intro_style"] = v
                if re.search(r"짧게|짧은", clause):
                    s.setdefault("intro_style", "pop")
            hit = True
        if re.search(r"하이라이트\s*(?:먼저|로\s*시작|부터)|예고편|티저|궁금하게\s*시작|훅|cold\s*open|teaser", clause, re.I):
            s["hook"] = "off" if _neg(clause, r"하이라이트|예고편|티저|훅|teaser") else "on"
            hit = True
        # --- captions
        if "caption" in ctx and not ("title" in s and re.search(r"제목", clause)):
            if _neg(clause, CTX["caption"]) and not re.search(r"박스\s*없이|배경\s*없이", clause):
                s["captions"] = "off"
            else:
                v = _first(CAPTION_WORDS, clause)
                if v:
                    s["caption_style"] = v
                if re.search(r"크게|큼직|큰|잘\s*보이게|bigger|large", clause):
                    s["caption_size"] = 1.3
                elif re.search(r"작게|작은|smaller|small", clause):
                    s["caption_size"] = 0.8
                if re.search(r"(?:말|음성|목소리)(?:\s*하는\s*것)?\s*만|음성\s*자막만|speech\s*only", clause):
                    s["captions"] = "speech"
                elif re.search(r"스토리\s*자막만|설명\s*자막만", clause):
                    s["captions"] = "story"
                elif re.search(r"영어", clause):
                    s["lang"] = "en"
            hit = True
        # --- music
        if "music" in ctx or re.search(r"로파이|lo-?fi|피아노|어쿠스틱|edm|케이팝", clause, re.I):
            if _neg(clause, r"음악|노래|bgm|브금|배경음|music") and not re.search(r"(?:바꾸|교체)", clause):
                s["music"] = "none"
            else:
                g = _first(GENRE_WORDS, clause)
                if g:
                    s["music_genre"] = g
                elif re.search(r"신나|경쾌|밝은|upbeat", clause):
                    s["music_genre"] = "pop"
                elif re.search(r"잔잔|차분|조용|calm", clause):
                    s["music_genre"] = "lofi"
                elif re.search(r"감동|뭉클|슬픈|emotional", clause):
                    s["music_genre"] = "piano"
                if re.search(r"(?:음악|노래|bgm)[^,]*?(?:크게|빵빵|loud)", clause, re.I):
                    s["music_volume"] = 1.3
                elif re.search(r"(?:음악|노래|bgm)[^,]*?(?:작게|은은|살짝|quiet)", clause, re.I):
                    s["music_volume"] = 0.7
                if re.search(r"한\s*곡|하나로|바꾸지|같은\s*노래|single", clause):
                    s["music_change"] = "single"
                elif re.search(r"챕터\s*마다|바꿔|바뀌|여러\s*곡|교체", clause):
                    s["music_change"] = "chapter"
            hit = True
        if re.search(r"원본\s*소리|현장음|현장\s*소리|목소리\s*살|소리\s*살려|asmr|자연\s*소리|natural\s*sound", clause, re.I):
            s["original_audio"] = 0.0 if _neg(clause, r"원본\s*소리|현장음|현장\s*소리|목소리|소리|asmr") else 0.9
            hit = True
        # --- colour
        if "color" in ctx or _first(LOOK_WORDS, clause):
            v = _first(LOOK_WORDS, clause)
            if v and not ("intro" in ctx and v in ("film", "camcorder")) and not (
                    "transition" in ctx and v == "film") and not ("caption" in ctx and v in ("natural",)):
                s["look"] = v
                hit = True
            elif "color" in ctx and re.search(r"밝게|환하게|bright", clause):
                s["look"] = "pastel"
                hit = True
            elif "color" in ctx:
                hit = True
        # --- transitions
        if "transition" in ctx:
            v = "cut" if _neg(clause, CTX["transition"]) else _first(TRANSITION_WORDS, clause)
            if v:
                s["transition_style"] = v
            hit = True
        # --- chapters
        if "chapter" in ctx or _first(CHAPTER_MODE_WORDS, clause):
            if "chapter" in ctx and _neg(clause, CTX["chapter"]):
                s["chapters"] = "off"
            else:
                mode = _first(CHAPTER_MODE_WORDS, clause)
                if mode:
                    s["chapters"] = mode
                if "chapter" in ctx:
                    cs = _first(CHAPTER_STYLE_WORDS, re.sub(r"챕터|넘김", "", clause))
                    if cs:
                        s["chapter_style"] = cs
            hit = True
        # --- ending
        if "ending" in ctx:
            if _neg(clause, CTX["ending"]) and not re.search(r"구독", clause):
                s["outro"] = False
            else:
                v = _first(OUTRO_WORDS, clause)
                if v:
                    s["outro_style"] = v
            hit = True
        elif re.search(r"구독|좋아요\s*(?:유도|버튼)", clause):
            s["outro_style"] = "subscribe"
            hit = True
        m = re.search(r"(?:엔드\s*스크린|최종\s*화면|엔딩\s*화면\s*공간|end\s*screen)[^\d]*(\d+)?", clause, re.I)
        if m:
            s["endscreen"] = (0.0 if _neg(clause, r"엔드\s*스크린|최종\s*화면|end\s*screen")
                              else float(min(20, max(5, int(m.group(1) or 20)))))
            hit = True
        # --- mood / pace
        if re.search(r"잔잔|차분|느긋|여유|힐링|조용|편안|calm|relax|chill", clause, re.I):
            s.setdefault("pace", 0.8)
            s.setdefault("transition_style", "smooth")
            hit = True
        if re.search(r"신나|경쾌|발랄|활기|에너지|역동|박진감|속도감|빠른\s*템포|템포\s*빠르|빠르게\s*(?:편집|넘어|전개)|upbeat|energetic|fast\s*pace",
                     clause, re.I):
            s["pace"] = 1.3
            hit = True
        elif re.search(r"(?:느리게|천천히)(?!.*(?:모션|motion))|느린\s*템포|slow\s*pace", clause, re.I):
            s["pace"] = 0.75
            hit = True
        if re.search(r"감성|감성적|aesthetic", clause, re.I) and "look" not in s:
            s["look"] = "film" if (s.get("style") in (None, "daily", "vlog", "lofi")) else s.get("look", "warm")
            hit = True
        if re.search(r"귀엽|귀여운|깜찍|사랑스럽|러블리|cute|lovely", clause, re.I):
            s.setdefault("caption_style", "handwriting")
            s.setdefault("look", "pastel")
            s.setdefault("music_genre", "acoustic")
            s.setdefault("intro_style", "handwriting")
            hit = True
        if re.search(r"세련|고급|럭셔리|우아|elegant|luxury|classy", clause, re.I):
            s.setdefault("intro_style", "minimal")
            s.setdefault("caption_style", "minimal")
            s.setdefault("transition_style", "smooth")
            s.setdefault("look", "film")
            hit = True
        if re.search(r"몽환|꿈\s*같|dreamy", clause, re.I):
            s.setdefault("look", "pastel")
            s.setdefault("transition_style", "smooth")
            s.setdefault("music_genre", "piano")
            hit = True
        if re.search(r"청춘|풋풋|youth", clause, re.I):
            s.setdefault("look", "film")
            s.setdefault("music_genre", "acoustic")
            hit = True
        if re.search(r"90년대|2000년대|추억\s*돋|레트로\s*감성", clause):
            s.setdefault("look", "camcorder")
            s.setdefault("date_stamp", True)
            hit = True
        if re.search(r"분위기\s*있|무드\s*있|moody", clause, re.I):
            s.setdefault("look", "moody")
            hit = True
        if re.search(r"감동|뭉클|울컥|touching", clause):
            s.setdefault("music_genre", "piano")
            s.setdefault("pace", 0.8)
            hit = True
        # --- effects
        if re.search(r"레터\s*박스|시네마\s*바|위아래\s*검|letterbox", clause, re.I):
            s["letterbox"] = not _neg(clause, r"레터\s*박스|시네마\s*바|letterbox")
            hit = True
        if re.search(r"자막\s*(을|이|를|은)?\s*(다양|여러\s*가지|다채|변화)", clause):
            s["caption_variety"] = True
            hit = True
        elif re.search(r"자막\s*(을|이|를|은)?\s*(통일|일정|한\s*가지|똑같이)", clause):
            s["caption_variety"] = False
            hit = True
        if re.search(r"이모지|이모티콘|스티커|emoji|sticker", clause, re.I):
            s["stickers"] = not _neg(clause, r"이모지|이모티콘|스티커|emoji|sticker")
            hit = True
        if re.search(r"전환\s*(효과|애니|모션)|트랜지션\s*(효과|애니)|화려한\s*전환|transition\s*(fx|effect|animation)", clause, re.I):
            s["transition_fx"] = not _neg(clause, r"전환\s*(효과|애니|모션)|트랜지션\s*(효과|애니)|화려한\s*전환|transition")
            hit = True
        if re.search(r"그레인|필름\s*입자|노이즈|grain", clause, re.I):
            s["grain"] = not _neg(clause, r"그레인|입자|노이즈|grain")
            hit = True
        if re.search(r"날짜\s*(?:스탬프|표시|넣)|시간\s*표시|타임\s*스탬프|date\s*stamp", clause, re.I):
            s["date_stamp"] = not _neg(clause, r"날짜|시간|스탬프|stamp")
            hit = True
        if re.search(r"타임\s*랩스|빨리\s*감기|fast\s*forward|time\s*lapse", clause, re.I):
            s["timelapse"] = not _neg(clause, r"타임\s*랩스|빨리\s*감기|lapse")
            hit = True
        if re.search(r"분할\s*화면|콜라주|여러\s*장\s*(?:한\s*화면|같이)|split\s*screen|collage", clause, re.I):
            s["collage"] = not _neg(clause, r"분할|콜라주|collage|split")
            hit = True
        if re.search(r"슬로\s*모션|슬로우\s*모션|slow\s*motion|slo-?mo", clause, re.I):
            s["slow_motion"] = not _neg(clause, r"슬로|slo")
            hit = True
        if re.search(r"효과음|sfx|sound\s*effect", clause, re.I):
            s["sfx"] = not _neg(clause, r"효과음|sfx|effect")
            hit = True
        # --- order / focus / quality / language
        if re.search(r"시간\s*순|날짜\s*순|찍은\s*순서|chronolog", clause, re.I):
            s["order"] = "time"
            hit = True
        elif re.search(r"랜덤|섞어|무작위|shuffle|random", clause, re.I):
            s["order"] = "shuffle"
            hit = True
        elif re.search(r"이름\s*순|파일\s*순서|올린\s*순서", clause):
            s["order"] = "name"
            hit = True
        if re.search(r"사람\s*(?:위주|중심|많이)|얼굴\s*(?:위주|많이)|인물\s*(?:위주|중심)|people", clause, re.I):
            s["focus"] = "people"
            hit = True
        elif re.search(r"풍경\s*(?:위주|중심|많이)|경치|scenery|landscape\s*shots", clause, re.I):
            s["focus"] = "scenery"
            hit = True
        if re.search(r"고화질|화질\s*(?:좋게|높게|최고)|high\s*quality", clause, re.I):
            s["quality"] = "high"
            hit = True
        elif re.search(r"미리\s*보기|빨리\s*(?:만들|확인)|빠르게\s*(?:만들|확인)|draft|preview", clause, re.I):
            s["quality"] = "draft"
            hit = True
        if re.search(r"영어로|english", clause, re.I) and "caption" not in ctx:
            s["lang"] = "en"
            hit = True
        # the clause was about duration / aspect / style / topic -> understood
        if _duration(clause) or re.search(r"세로|가로|쇼츠|릴스|정사각|인스타|9:16|16:9|1:1|4:5", clause):
            hit = True
        if _first(STYLE_WORDS, clause) or (out.topic and out.topic.split()[0] in clause):
            hit = True
        if not hit and not FILLER.match(clause) and len(clause) >= 2:
            unknown.append(clause)
    # consistency: requested an intro style but also "no intro" elsewhere -> keep the explicit style
    if s.get("intro") is False:
        s.pop("hook", None)
    if s.get("style") == "shorts":
        s.setdefault("aspect", "9:16")
    out.settings = s
    out.unknown = unknown[:6]
    out.notes = describe(s, out.topic)
    return out


def describe(s: dict, topic: str = "") -> list[str]:
    """Readable Korean summary of settings (used by the request panel)."""
    notes = []
    if topic:
        notes.append(f"주제: {topic}")
    if "style" in s and s["style"] in STYLE_NAMES:
        notes.append(f"스타일: {get_style(s['style']).label}")
    if "duration" in s:
        d = int(round(s["duration"]))
        notes.append(f"영상 길이: 약 {d // 60}분 {d % 60}초" if d >= 60 and d % 60 else
                     (f"영상 길이: 약 {d // 60}분" if d >= 60 else f"영상 길이: 약 {d}초"))
    if "aspect" in s:
        notes.append(f"화면 비율: {s['aspect']}" + (" (세로)" if s["aspect"] == "9:16" else ""))
    if "pace" in s:
        notes.append("편집 템포: " + ("빠르게" if s["pace"] > 1.05 else "느긋하게" if s["pace"] < 0.95 else "보통"))
    if s.get("intro") is False:
        notes.append("인트로: 없음")
    elif "intro_style" in s and s["intro_style"] in INTRO_STYLES:
        notes.append(f"인트로: {INTRO_STYLES[s['intro_style']][0]}")
    if "hook" in s:
        notes.append("하이라이트 오프닝: " + ("켜기" if s["hook"] == "on" else "끄기"))
    if "title" in s:
        notes.append(f"제목: '{s['title']}'")
    if "subtitle" in s:
        notes.append(f"부제목: '{s['subtitle']}'")
    if s.get("captions") == "off":
        notes.append("자막: 없음")
    else:
        parts = []
        if "caption_style" in s:
            parts.append(CAPTION_PRESETS[s["caption_style"]][0])
        if "caption_size" in s:
            parts.append("크게" if s["caption_size"] > 1 else "작게")
        if s.get("captions") == "speech":
            parts.append("음성 자막만")
        elif s.get("captions") == "story":
            parts.append("스토리 자막만")
        if parts:
            notes.append("자막: " + ", ".join(parts))
    if s.get("music") == "none":
        notes.append("배경음악: 없음")
    else:
        parts = []
        if "music_genre" in s:
            parts.append(GENRE_LABELS.get(s["music_genre"], s["music_genre"]))
        if "music_volume" in s:
            parts.append("크게" if s["music_volume"] > 1 else "은은하게")
        if s.get("music_change") == "single":
            parts.append("한 곡으로")
        elif s.get("music_change") == "chapter":
            parts.append("챕터마다 다른 곡")
        if parts:
            notes.append("배경음악: " + ", ".join(parts))
    if "original_audio" in s:
        notes.append("현장음(원본 소리): " + ("살리기" if s["original_audio"] > 0 else "끄기"))
    if "look" in s and s["look"] in LOOKS:
        notes.append(f"색감: {LOOKS[s['look']][0]}")
    if "transition_style" in s and s["transition_style"] in TRANSITION_SETS:
        notes.append(f"전환 효과: {TRANSITION_SETS[s['transition_style']]['label']}")
    if "chapters" in s and s["chapters"] in CHAPTER_MODES:
        notes.append(f"챕터: {CHAPTER_MODES[s['chapters']][0]}")
    if "chapter_style" in s and s["chapter_style"] in CHAPTER_STYLES:
        notes.append(f"중간 넘김: {CHAPTER_STYLES[s['chapter_style']][0]}")
    if "chapter_names" in s:
        notes.append("챕터 이름: " + " / ".join(s["chapter_names"]))
    if s.get("outro") is False:
        notes.append("엔딩: 없음")
    elif "outro_style" in s and s["outro_style"] in OUTRO_STYLES:
        notes.append(f"엔딩: {OUTRO_STYLES[s['outro_style']][0]}")
    if "outro_text" in s:
        notes.append(f"엔딩 문구: '{s['outro_text']}'")
    if "endscreen" in s:
        notes.append(f"유튜브 최종 화면 공간: {int(s['endscreen'])}초" if s["endscreen"] else "최종 화면 공간: 없음")
    labels = {"letterbox": "레터박스", "grain": "필름 그레인", "date_stamp": "날짜 스탬프", "timelapse": "타임랩스",
              "collage": "분할 화면", "slow_motion": "슬로모션", "sfx": "효과음", "stickers": "이모지 스티커", "caption_variety": "자막 다양화",
              "transition_fx": "전환 애니메이션"}
    for k, lab in labels.items():
        if k in s:
            notes.append(f"{lab}: {'켜기' if s[k] else '끄기'}")
    if "order" in s:
        notes.append("순서: " + {"time": "찍은 시간순", "shuffle": "랜덤", "name": "파일 이름순"}[s["order"]])
    if "focus" in s:
        notes.append("장면 선택: " + ("사람 위주" if s["focus"] == "people" else "풍경 위주"))
    if "quality" in s:
        notes.append("화질: " + ("고화질" if s["quality"] == "high" else "빠른 미리보기"))
    if s.get("lang") == "en":
        notes.append("언어: 영어")
    return notes


# ---------------------------------------------------------------------------------------------- apply

def apply_request(settings, interp: Interpretation, explicit: set | None = None) -> list[str]:
    """Copy understood values onto Settings unless the user set that field explicitly. Returns applied keys."""
    from ..config import Settings

    defaults = Settings()
    explicit = explicit or set()
    applied = []
    for k, v in interp.settings.items():
        if not hasattr(settings, k) or k in explicit:
            continue
        cur = getattr(settings, k)
        # only fill in what is still at its default ("auto"): anything set on purpose wins
        if cur == getattr(defaults, k) or cur in (None, "", "auto"):
            setattr(settings, k, v)
            applied.append(k)
    if getattr(settings, "duration", None):
        settings.duration = float(min(MAX_DURATION, max(5.0, settings.duration)))
    return applied


# ---------------------------------------------------------------------------------------------- Claude

def claude_interpret(text: str, base: Interpretation, model: str) -> Interpretation | None:
    """Let Claude read the request with the option catalogue (only when an API key is configured)."""
    from . import claude

    if not text.strip() or not claude.available():
        return None
    try:
        import anthropic
    except ImportError:
        return None
    enum = lambda d: sorted(d)  # noqa: E731
    schema = {
        "type": "object",
        "properties": {
            "style": {"type": "string", "enum": ["", *STYLE_NAMES]},
            "duration_seconds": {"type": "number"},
            "aspect": {"type": "string", "enum": ["", "16:9", "9:16", "1:1", "4:5"]},
            "pace": {"type": "string", "enum": ["", "slow", "normal", "fast"]},
            "intro_style": {"type": "string", "enum": ["", "none", *enum(INTRO_STYLES)]},
            "hook": {"type": "string", "enum": ["", "on", "off"]},
            "title": {"type": "string"},
            "outro_text": {"type": "string"},
            "outro_style": {"type": "string", "enum": ["", "none", *enum(OUTRO_STYLES)]},
            "captions": {"type": "string", "enum": ["", "auto", "speech", "story", "off"]},
            "caption_style": {"type": "string", "enum": ["", *enum(CAPTION_PRESETS)]},
            "caption_bigger": {"type": "string", "enum": ["", "bigger", "smaller"]},
            "music": {"type": "string", "enum": ["", "on", "none"]},
            "music_genre": {"type": "string", "enum": ["", *GENRE_LABELS]},
            "look": {"type": "string", "enum": ["", *enum(LOOKS)]},
            "transition_style": {"type": "string", "enum": ["", *enum(TRANSITION_SETS)]},
            "chapters": {"type": "string", "enum": ["", *enum(CHAPTER_MODES)]},
            "chapter_style": {"type": "string", "enum": ["", *enum(CHAPTER_STYLES)]},
            "chapter_names": {"type": "array", "items": {"type": "string"}},
            "topic": {"type": "string"},
            "not_understood": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["style", "duration_seconds", "aspect", "pace", "intro_style", "hook", "title", "outro_text",
                     "outro_style", "captions", "caption_style", "caption_bigger", "music", "music_genre", "look",
                     "transition_style", "chapters", "chapter_style", "chapter_names",
                     "topic", "not_understood"],
        "additionalProperties": False,
    }
    prompt = ("Map this video-editing request to the options. Use \"\" (or 0 / []) for anything the request does not "
              "mention. Never invent a title unless the request gives one.\n\nRequest:\n" + text)
    try:
        client = anthropic.Anthropic(timeout=60.0, max_retries=1)
        resp = client.messages.create(model=model, max_tokens=2000,
                                      messages=[{"role": "user", "content": prompt}],
                                      output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}})
        data = json.loads(next(b.text for b in resp.content if getattr(b, "type", "") == "text"))
    except Exception:
        return None
    s = dict(base.settings)
    simple = ["style", "aspect", "intro_style", "hook", "outro_style", "caption_style", "music_genre", "look",
              "transition_style", "chapters", "chapter_style"]
    for k in simple:
        if data.get(k):
            if k == "intro_style" and data[k] == "none":
                s["intro"] = False
            elif k == "outro_style" and data[k] == "none":
                s["outro"] = False
            else:
                s[k] = data[k]
    if data.get("duration_seconds"):
        s["duration"] = float(min(MAX_DURATION, max(5.0, data["duration_seconds"])))
    if data.get("pace"):
        s["pace"] = {"slow": 0.75, "normal": 1.0, "fast": 1.3}[data["pace"]]
    for k in ("title", "outro_text"):
        if data.get(k):
            s[k] = str(data[k])[:40]
    if data.get("captions"):
        s["captions"] = data["captions"]
    if data.get("caption_bigger"):
        s["caption_size"] = 1.3 if data["caption_bigger"] == "bigger" else 0.8
    if data.get("music") == "none":
        s["music"] = "none"
    if data.get("chapter_names"):
        s["chapter_names"] = [str(n)[:20] for n in data["chapter_names"]][:12]
    res = Interpretation(settings=s, topic=data.get("topic") or base.topic, source="claude",
                         unknown=[str(u) for u in data.get("not_understood", [])][:6])
    res.notes = describe(s, res.topic)
    return res


def interpret(text: str, lang: str = "ko", use_llm: bool = True, model: str = "claude-opus-5-5") -> Interpretation:
    base = parse_request(text, lang)
    if use_llm:
        better = claude_interpret(text, base, model)
        if better is not None:
            return better
    return base
