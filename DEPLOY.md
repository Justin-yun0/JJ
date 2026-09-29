# 서버 배포 가이드 (Docker · 로그인 · 자동 정리 · 모바일 앱)

서버에 한 번 올려 두면 **휴대폰에서 앱처럼** 사진·영상을 골라 영상을 만들 수 있습니다.
무거운 편집·렌더링은 서버가 하고, 휴대폰은 고르고 올리고 받기만 합니다.

```
휴대폰 앱(PWA)  ──HTTPS──▶  Caddy (자동 인증서)  ──▶  JJ AI 영상 서버 (Docker)
 사진 고르기 · 진행률 · 공유/저장                         로그인 · 작업 대기열 · AI 편집 · 자동 정리
```

---

## 1. 준비물

| 항목 | 권장 |
|---|---|
| 서버 | 리눅스 VPS/클라우드 (Ubuntu 22.04+), **CPU 4코어 이상 · RAM 8GB 이상 · 디스크 50GB 이상** |
| 도메인 | 예: `video.내도메인.com` — DNS **A 레코드**를 서버 IP로 연결 |
| 열어둘 포트 | 80, 443 (방화벽/보안그룹) |

> 1080p 1분 영상 렌더링에 4코어 기준 약 2분 걸립니다. 사용자가 많으면 코어 수를 늘리고
> `AIVIDEO_CONCURRENT_JOBS` 를 2 이상으로 올리세요.

## 2. 설치 (처음 한 번)

```bash
# Docker 설치 (Ubuntu)
curl -fsSL https://get.docker.com | sh

# 코드 받기
git clone https://github.com/Justin-yun0/JJ.git
cd JJ

# 설정 파일 만들기
cp .env.example .env
nano .env        # DOMAIN, AIVIDEO_ADMIN_USER, AIVIDEO_ADMIN_PASSWORD 는 꼭 바꾸세요

# 실행 (처음에는 이미지 빌드로 몇 분 걸립니다)
docker compose up -d --build
```

잠시 뒤 `https://video.내도메인.com` 에 접속하면 로그인 화면이 나옵니다. HTTPS 인증서는 Caddy가
Let's Encrypt로 **자동 발급·자동 갱신**합니다.

상태 확인:

```bash
docker compose ps              # app 이 (healthy) 이면 정상
docker compose logs -f app     # 서버 로그
```

## 3. 휴대폰에 앱으로 설치

| 휴대폰 | 방법 |
|---|---|
| **아이폰** | Safari로 접속 → 아래쪽 **공유 버튼(□↑)** → **홈 화면에 추가** |
| **안드로이드** | Chrome으로 접속 → 화면의 **앱 설치** 버튼, 또는 메뉴(⋮) → **앱 설치** |

설치하면 홈 화면에 **AI 영상** 아이콘이 생기고, 주소창 없는 전체 화면 앱으로 실행됩니다.
안드로이드는 갤러리에서 사진을 고른 뒤 **공유 → AI 영상**으로 바로 보낼 수도 있습니다.

### 앱 사용 흐름

1. **만들기** 탭 → 갤러리에서 사진·영상 고르기
2. 올릴 곳 고르기 (쇼츠·릴스 9:16 / 유튜브 16:9 / 인스타 4:5 / 1:1) → 분위기 고르기
3. **영상 만들기** → 올리기가 끝나면 앱을 닫아도 서버에서 계속 만듭니다
4. **내 영상** 탭에서 완성본 재생 → **공유 · 사진첩에 저장**으로 갤러리 저장이나 카카오톡·인스타 공유
5. 마음에 안 들면 **다른 분위기로 다시 만들기** (다시 올릴 필요 없음)

사진은 휴대폰에서 영상에 충분한 크기(긴 변 3072px)로 줄여서 올리기 때문에 데이터와 시간이 크게 절약되고,
촬영 날짜 정보는 그대로 유지됩니다. 올리는 동안에는 화면이 꺼지지 않게 해 둡니다.

## 4. 계정 관리

- `.env` 의 `AIVIDEO_ADMIN_USER / AIVIDEO_ADMIN_PASSWORD` 로 **첫 관리자**가 자동 생성됩니다.
- 관리자는 앱의 **설정 → 사용자**에서 계정을 추가·삭제하고 비밀번호를 재설정할 수 있습니다.
- `.env` 에 `AIVIDEO_SIGNUP_CODE=우리가족2026` 처럼 **초대 코드**를 넣으면, 코드를 아는 사람이 직접 가입할 수 있습니다.
- 명령어로도 관리할 수 있습니다:

```bash
docker compose exec -u app app python -m aivideo user add 친구1          # 비밀번호 입력 창이 나옵니다
docker compose exec -u app app python -m aivideo user add 동생 --admin
docker compose exec -u app app python -m aivideo user list
docker compose exec -u app app python -m aivideo user passwd 친구1
docker compose exec -u app app python -m aivideo user delete 친구1
```

각 사용자는 **자기 영상만** 볼 수 있습니다. 관리자도 다른 사람의 영상은 볼 수 없습니다(개수·용량만 확인).

## 5. 자동 정리

서버가 30분마다 저장 공간을 정리합니다 (`.env` 에서 조절).

| 설정 | 기본값 | 내용 |
|---|---|---|
| `AIVIDEO_RETENTION_HOURS` | 72 | 완성된 영상과 작업 기록을 이 시간 뒤 삭제 |
| `AIVIDEO_INPUT_RETENTION_HOURS` | 24 | 올린 원본 사진·영상 삭제 (완성 영상은 남음, '다시 만들기'만 불가) |
| `AIVIDEO_DRAFT_HOURS` | 6 | 올리다 중단된 작업 삭제 |
| `AIVIDEO_MIN_FREE_GB` | 5 | 디스크 여유가 이보다 적으면 오래된 영상부터 삭제 |
| `AIVIDEO_CLEANUP_MINUTES` | 30 | 정리 주기 |

그 밖에 주인 없는 폴더, 렌더링 중 비정상 종료로 남은 임시 폴더, 14일 지난 분석 캐시도 지웁니다.
관리자는 앱의 **설정 → 서버 상태**에서 사용량을 보고 **지금 정리하기**를 누를 수 있습니다.

## 6. 보안

- 비밀번호는 scrypt 해시로만 저장, 로그인 실패는 10분에 5회로 제한
- 로그인 쿠키: `Secure · HttpOnly · SameSite=Lax`, 비밀번호를 바꾸면 다른 기기는 자동 로그아웃
- 모든 변경 요청에 CSRF 방어 헤더 검사, 보안 헤더(CSP, HSTS, X-Frame-Options) 적용
- 업로드 파일 형식·개수·용량 제한, 파일 이름 정리, 다른 사용자의 파일 접근 차단
- 컨테이너는 root가 아닌 `app` 사용자로 실행, 앱 포트(7860)는 서버 내부(127.0.0.1)에만 열림

## 7. 업데이트 · 백업 · 문제 해결

```bash
git pull && docker compose up -d --build      # 새 버전으로 업데이트 (데이터 유지)
tar czf backup.tgz data/aivideo.db .env        # 계정·작업 기록 백업 (영상은 보관 기간 뒤 지워지는 임시 파일)
docker compose restart app                     # 재시작 (진행 중이던 작업은 '다시 만들기'로 이어서)
docker compose down                            # 중지
```

| 증상 | 해결 |
|---|---|
| HTTPS 인증서가 안 생김 | DNS A 레코드가 서버 IP를 가리키는지, 80/443 포트가 열려 있는지 확인 후 `docker compose logs caddy` |
| 도메인 없이 테스트 | `.env` 에 `DOMAIN=localhost` (자체 서명 인증서) 또는 서버 내부에서 `http://127.0.0.1:7860` |
| 큰 영상이 안 올라감 | `.env` 의 `AIVIDEO_MAX_UPLOAD_MB`, `CADDY_MAX_UPLOAD` 를 늘리기 |
| 첫 음성 자막이 느림 | 처음 한 번 음성 인식 모델(약 500MB)을 `data/models` 에 내려받습니다 |
| 회사망 등에서 빌드 중 인증서 오류 | 회사 프록시 인증서로 `docker build --secret id=extra_ca,src=회사인증서.crt .` |
| 이미지 크기를 줄이고 싶음 | `.env` 에 `WITH_AI=0` (Claude·음성 자막 제외) 후 다시 빌드 |

### Docker 없이 실행

```bash
pip install -r requirements-server.txt -r requirements-ai.txt
export AIVIDEO_ADMIN_USER=admin AIVIDEO_ADMIN_PASSWORD='긴비밀번호' AIVIDEO_DATA=./server_data
python -m aivideo serve --port 7860
```

HTTPS가 없으면 휴대폰 앱 설치와 일부 기능(사진첩 저장 공유)이 제한되므로, 외부에 공개할 때는 Caddy·nginx 같은
HTTPS 프록시를 앞에 두고 `AIVIDEO_BEHIND_PROXY=1` 을 설정하세요.
