import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(scope="session", autouse=True)
def _isolated_cache(tmp_path_factory):
    os.environ["AIVIDEO_CACHE"] = str(tmp_path_factory.mktemp("cache"))
    os.environ["AIVIDEO_NO_LLM"] = "1"
    import aivideo.utils as u

    u.CACHE_DIR = Path(os.environ["AIVIDEO_CACHE"])
    import aivideo.analysis as a
    import aivideo.ai.transcribe as t

    a.CACHE_DIR = u.CACHE_DIR
    t.CACHE_DIR = u.CACHE_DIR
    yield


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory):
    from media_factory import make_set

    return make_set(tmp_path_factory.mktemp("media") / "제주 여행", n_photos=6, videos=True, days=2)
