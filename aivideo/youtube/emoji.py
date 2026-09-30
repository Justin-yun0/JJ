"""How top videos on a topic use emojis in their titles."""
from __future__ import annotations

import re
from collections import Counter

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF☀-➿⭐‼]")


def emoji_stats(titles: list[str]) -> dict:
    titles = [t for t in titles if t]
    if not titles:
        return {}
    share = sum(1 for t in titles if EMOJI_RE.search(t)) / len(titles)
    top = [e for e, _ in Counter(ch for t in titles for ch in EMOJI_RE.findall(t)).most_common(8)]
    return {"emoji_share": round(share, 3), "emojis": top}
