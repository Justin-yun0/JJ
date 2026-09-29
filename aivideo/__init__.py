"""JJ AI Video Studio - 사진과 영상을 넣으면 AI가 자동으로 편집해 주는 영상 제작 프로그램."""

__version__ = "2.0.0"

__all__ = ["Settings", "create_video", "__version__"]


def __getattr__(name):  # lazy imports keep `python -m aivideo --help` fast
    if name == "Settings":
        from .config import Settings

        return Settings
    if name == "create_video":
        from .pipeline import create_video

        return create_video
    raise AttributeError(name)
