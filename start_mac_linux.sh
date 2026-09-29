#!/usr/bin/env bash
# JJ AI 영상 스튜디오 실행 (macOS / Linux)
set -e
cd "$(dirname "$0")"

PY=python3
command -v $PY >/dev/null 2>&1 || { echo "Python 3.10 이상이 필요합니다: https://www.python.org/downloads/"; exit 1; }

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/2] 처음 실행 준비 중... (몇 분 걸릴 수 있어요)"
  $PY -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
fi

# 프로그램을 새 버전으로 바꾸면 필요한 구성요소 목록도 바뀝니다: 바뀐 경우에만 자동으로 설치
cat requirements.txt requirements-ai.txt > .venv/req-wanted.txt
if ! cmp -s .venv/req-wanted.txt .venv/req-installed.txt; then
  echo "필요한 구성요소를 설치하는 중... (몇 분 걸릴 수 있어요)"
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -m pip install -r requirements-ai.txt || echo "(선택 AI 구성요소 설치 실패 - 음성 자막 없이 기본 기능은 정상 동작합니다)"
  cp .venv/req-wanted.txt .venv/req-installed.txt
fi

echo "[2/2] JJ AI 영상 스튜디오를 실행합니다. 브라우저가 자동으로 열립니다."
exec .venv/bin/python -m aivideo web "$@"
