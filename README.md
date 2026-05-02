# cinebot-tts

CineBot용 TTS 데몬 서버. CosyVoice2 / F5-TTS를 FastAPI로 데몬화해 모델 1회 로딩으로 속도 대폭 개선.

## 구성

| 파일 | 역할 | 포트 | conda 환경 |
|------|------|------|------------|
| `cosy_server.py` | CosyVoice2-0.5B zero-shot 클로닝 | 15002 | `cosyvoice` |
| `f5_server.py` | F5-TTS zero-shot 클로닝 | 15003 | `f5tts` |
| `start.sh` | 데몬 기동 스크립트 | — | — |

Qwen3-TTS는 CineBot uvicorn 내 MLX 데몬으로 별도 운영.

## 전제 조건

- **CosyVoice2**: `~/workspace-egov/youtube-top/python-server/cosyvoice/` 에 체크아웃 + `pretrained_models/CosyVoice2-0.5B` 존재
- **F5-TTS**: `conda activate f5tts && pip install f5-tts` 설치 완료
- **공통**: 각 conda 환경에 `fastapi`, `uvicorn`, `whisper` 설치

## 시작

```bash
# 둘 다
./start.sh all

# 개별
./start.sh cosy   # port 15002
./start.sh f5     # port 15003
```

## API

### CosyVoice2 (port 15002)

```
GET  /health
POST /infer
  body: { text, ref_audio_path, ref_text?, speed?, output_path? }
  return: { success, output_path, duration, sr, transcribed_ref_text?, processing_time }

POST /transcribe
  body: { ref_audio_path }
  return: { success, text }
```

### F5-TTS (port 15003)

동일한 API 구조 (`/health`, `/infer`, `/transcribe`).

## MPS 지원 (Apple Silicon)

- **CosyVoice2**: `PYTORCH_ENABLE_MPS_FALLBACK=1` — HiFiGAN 일부 연산만 CPU fallback, 나머지 MPS
- **F5-TTS**: MPS 완전 지원 (자동 감지)

## CineBot 연동

`python-server/services/tts_daemon_client.py` 가 HTTP 클라이언트 역할.

- 데몬 미실행 시 자동 subprocess fallback
- `transcribed_ref_text` 수신 시 voice_profile DB에 자동 write-back
- `GET /tts/daemon-status` 로 3엔진 상태 한번에 조회

```python
from services.tts_daemon_client import generate_cosy_via_daemon, generate_f5_via_daemon

result = await generate_cosy_via_daemon(
    text="안녕하세요",
    ref_audio_path="/path/to/ref.wav",
    voice_profile_id="uuid",  # write-back용
)
```
