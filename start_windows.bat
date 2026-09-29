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
)

rem 프로그램을 새 버전으로 바꾸면 필요한 구성요소 목록도 바뀝니다: 바뀐 경우에만 자동으로 설치
copy /b /y requirements.txt+requirements-ai.txt ".venv\req-wanted.txt" > nul
fc /b ".venv\req-wanted.txt" ".venv\req-installed.txt" > nul 2> nul
if errorlevel 1 (
    echo 필요한 구성요소를 설치하는 중... ^(몇 분 걸릴 수 있어요^)
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo 설치에 실패했습니다. 인터넷 연결을 확인하고 다시 실행해 주세요.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements-ai.txt
    if errorlevel 1 echo ^(선택 AI 구성요소 설치 실패 - 음성 자막 없이 기본 기능은 정상 동작합니다^)
    copy /y ".venv\req-wanted.txt" ".venv\req-installed.txt" > nul
)

echo [2/2] JJ AI 영상 스튜디오를 실행합니다. 브라우저가 자동으로 열립니다.
".venv\Scripts\python.exe" -m aivideo web
pause
