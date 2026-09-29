@echo off
chcp 65001 > nul
cd /d "%~dp0"
title JJ AI 영상 스튜디오

where py > nul 2> nul
if %errorlevel%==0 (set PY=py -3) else (set PY=python)

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] 처음 실행 준비 중... ^(몇 분 걸릴 수 있어요^)
    %PY% -m venv .venv
    if errorlevel 1 (
        echo Python 3.10 이상이 필요합니다: https://www.python.org/downloads/  ^(설치 시 "Add Python to PATH" 체크^)
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if exist requirements-ai.txt ".venv\Scripts\python.exe" -m pip install -r requirements-ai.txt
)

echo [2/2] JJ AI 영상 스튜디오를 실행합니다. 브라우저가 자동으로 열립니다.
".venv\Scripts\python.exe" -m aivideo web
pause
