from aivideo.ai.request import apply_request, parse_request, topic_of
from aivideo.config import Settings


def test_full_korean_request():
    it = parse_request("제주도 가족여행 브이로그. 잔잔하고 따뜻한 느낌으로 5분 정도, 인트로는 시네마틱하게, 자막은 크게, "
                       "날짜별로 챕터 나눠줘. 마지막엔 '또 만나요' 문구 넣어줘")
    s = it.settings
    assert s["duration"] == 300 and s["style"] == "travel" and s["look"] == "warm" and s["pace"] < 1
    assert s["intro_style"] == "cinematic" and s["caption_size"] > 1 and s["chapters"] == "day"
    assert s["outro_text"] == "또 만나요"
    assert it.topic == "제주도 가족여행 브이로그" and not it.unknown
    assert any("5분" in n for n in it.notes)


def test_negation_is_local_to_its_keyword():
    s = parse_request("음악 없이 현장음 살려서 10분짜리 캠핑 브이로그").settings
    assert s["music"] == "none" and s["original_audio"] > 0 and s["duration"] == 600
    s = parse_request("인트로 없이 바로 시작하고 엔딩에 구독 버튼, 엔드스크린 20초").settings
    assert s["intro"] is False and s["outro_style"] == "subscribe" and s["endscreen"] == 20
    assert "duration" not in s        # "20초" belongs to the end screen, not the video length


def test_title_chapter_names_and_styles():
    it = parse_request("제목은 '성수동 카페 투어'로 해줘. 필름 감성, 말풍선 자막, 챕터는 1. 카페 어니언, 2. 대림창고, 3. 서울숲")
    s = it.settings
    assert s["title"] == "성수동 카페 투어" and s["chapter_names"] == ["카페 어니언", "대림창고", "서울숲"]
    assert s["look"] == "film" and s["caption_style"] == "bubble" and not it.unknown
    s = parse_request("신나는 예능 느낌으로 1분 30초 쇼츠, 자막은 예능 자막으로").settings
    assert s["duration"] == 90 and s["aspect"] == "9:16" and s["pace"] > 1 and s["caption_style"] == "variety"
    s = parse_request("흑백으로 영화처럼, 레터박스 넣고 전환은 부드럽게, 피아노 음악").settings
    assert s["look"] == "mono" and s["letterbox"] is True and s["transition_style"] == "smooth"
    assert s["music_genre"] == "piano"


def test_english_and_unknown():
    s = parse_request("a relaxing travel vlog, 4 minutes, warm tones, no captions").settings
    assert s["duration"] == 240 and s["captions"] == "off" and s["look"] == "warm"
    it = parse_request("블라블라 알 수 없는 문장")
    assert it.unknown and not it.settings


def test_topic_extraction():
    assert topic_of("음악 없이 현장음 살려서 10분짜리 캠핑 브이로그") == "캠핑 브이로그"
    assert topic_of("고양이 사진으로 귀엽게") == "고양이"
    assert topic_of("잔잔하게 해줘") == ""


def test_explicit_settings_win_over_the_request():
    s = Settings(look="mono")
    it = parse_request("따뜻한 색감으로 3분")
    applied = apply_request(s, it, explicit={"look"})
    assert s.look == "mono" and s.duration == 180 and "duration" in applied
