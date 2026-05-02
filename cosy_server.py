"""CosyVoice2 FastAPI 데몬 — port 15002.

시작: conda run -n cosyvoice uvicorn cosy_server:app --host 0.0.0.0 --port 15002

- 모델 lazy 로딩: 첫 /infer 요청 시 로드 (서버 시작 시 즉시 로드 안 함)
- 아이들 타임아웃: 마지막 요청 후 IDLE_TIMEOUT_SEC(기본 180초) 경과 시 자동 언로드
  환경변수 COSY_IDLE_TIMEOUT 으로 오버라이드
- MPS 부분 활성: PYTORCH_ENABLE_MPS_FALLBACK=1 (HiFiGAN CPU fallback, 나머지 MPS)
- ref_text 없으면 Whisper 전사 후 transcribed_ref_text 반환 (CineBot DB write-back)
"""
from __future__ import annotations

import asyncio
import gc
import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import torch
import torchaudio
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("cosy_server")

# ── 경로 설정 ──────────────────────────────────────────────────────────────────
_THIS_DIR = Path(__file__).parent
_COSY_DIR = Path.home() / "workspace-egov" / "youtube-top" / "python-server" / "cosyvoice"
_MODEL_DIR = _COSY_DIR / "pretrained_models" / "CosyVoice2-0.5B"
_CACHE_DIR = _THIS_DIR / "cache" / "cosy"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(_COSY_DIR))
sys.path.insert(0, str(_COSY_DIR / "third_party" / "Matcha-TTS"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# ── 아이들 타임아웃 ────────────────────────────────────────────────────────────
_IDLE_TIMEOUT_SEC = int(os.environ.get("COSY_IDLE_TIMEOUT", "180"))
_IDLE_CHECK_INTERVAL = 15

# ── 모델 상태 ─────────────────────────────────────────────────────────────────
_model = None
_whisper_model = None
_state_lock = threading.RLock()
_last_used_at: float = 0.0
_active_requests: int = 0          # 진행 중인 추론 수 (언로드 가드)
_idle_thread_started = False

app = FastAPI(title="CosyVoice2 TTS Daemon")


# ── 모델 관리 ─────────────────────────────────────────────────────────────────

def _touch():
    global _last_used_at, _idle_thread_started
    with _state_lock:
        _last_used_at = time.time()
        if not _idle_thread_started:
            _idle_thread_started = True
            t = threading.Thread(target=_idle_watcher, name="cosy-idle", daemon=True)
            t.start()


def _idle_watcher():
    while True:
        try:
            time.sleep(_IDLE_CHECK_INTERVAL)
            with _state_lock:
                if _active_requests > 0:
                    continue
                if _model is None and _whisper_model is None:
                    continue
                idle_for = time.time() - _last_used_at
                if idle_for < _IDLE_TIMEOUT_SEC:
                    continue
            logger.info(f"[CosyVoice2] idle {idle_for:.0f}s > {_IDLE_TIMEOUT_SEC}s — 모델 언로드")
            _unload_models()
        except Exception as e:
            logger.warning(f"[CosyVoice2] idle watcher 예외: {e}")


def _unload_models():
    global _model, _whisper_model
    with _state_lock:
        if _model is not None:
            logger.info("[CosyVoice2] 모델 언로드")
            _model = None
        if _whisper_model is not None:
            logger.info("[CosyVoice2] Whisper 언로드")
            _whisper_model = None
    gc.collect()
    try:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _load_cosyvoice():
    global _model
    with _state_lock:
        if _model is not None:
            return _model
    logger.info(f"CosyVoice2 모델 로딩: {_MODEL_DIR}")
    from cosyvoice.cli.cosyvoice import AutoModel
    m = AutoModel(model_dir=str(_MODEL_DIR))
    with _state_lock:
        _model = m
    logger.info("CosyVoice2 모델 로딩 완료")
    return m


def _load_whisper():
    global _whisper_model
    with _state_lock:
        if _whisper_model is not None:
            return _whisper_model
    import whisper
    logger.info("Whisper base 모델 로딩")
    w = whisper.load_model("base")
    with _state_lock:
        _whisper_model = w
    logger.info("Whisper 로딩 완료")
    return w


# ── API ───────────────────────────────────────────────────────────────────────

class InferRequest(BaseModel):
    text: str
    ref_audio_path: str
    ref_text: str = ""
    speed: float = 0.88
    output_path: Optional[str] = None


@app.get("/health")
async def health():
    with _state_lock:
        loaded = _model is not None
        idle_for = round(time.time() - _last_used_at, 0) if _last_used_at else None
    return {
        "status": "ok",
        "model_loaded": loaded,
        "idle_timeout_sec": _IDLE_TIMEOUT_SEC,
        "idle_for_sec": idle_for,
        "active_requests": _active_requests,
    }


@app.post("/infer")
async def infer(req: InferRequest):
    global _active_requests

    ref_audio = Path(req.ref_audio_path)
    if not ref_audio.exists():
        return JSONResponse({"success": False, "error": f"레퍼런스 오디오 없음: {req.ref_audio_path}"}, status_code=400)

    out_path = req.output_path or str(_CACHE_DIR / f"cosy_{uuid.uuid4().hex[:8]}.wav")
    _touch()

    with _state_lock:
        _active_requests += 1

    start = time.time()

    def _run():
        model = _load_cosyvoice()
        _touch()

        ref_text = req.ref_text.strip()
        transcribed_text = None
        if not ref_text:
            w = _load_whisper()
            ref_text = w.transcribe(str(ref_audio), language="ko")["text"]
            transcribed_text = ref_text
            logger.info(f"Whisper 전사: {ref_text[:50]}...")

        chunks = []
        for _, j in enumerate(model.inference_zero_shot(
            req.text, ref_text, str(ref_audio), stream=False, speed=req.speed
        )):
            chunks.append(j["tts_speech"])

        audio = torch.cat(chunks, dim=-1)
        audio_s16 = (audio.cpu().clamp(-1.0, 1.0) * 32767).short()
        torchaudio.save(out_path, audio_s16, model.sample_rate, encoding="PCM_S", bits_per_sample=16)

        duration = audio.shape[-1] / model.sample_rate
        return {
            "success": True,
            "output_path": out_path,
            "duration": round(duration, 2),
            "sr": model.sample_rate,
            "transcribed_ref_text": transcribed_text,
        }

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, _run)
        result["processing_time"] = round(time.time() - start, 1)
        _touch()
        logger.info(f"[CosyVoice2] 완료: {out_path} ({result['duration']}초, {result['processing_time']}s)")
        return result
    except Exception as e:
        logger.error(f"[CosyVoice2] 오류: {e}", exc_info=True)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        with _state_lock:
            _active_requests -= 1


@app.post("/transcribe")
async def transcribe(body: dict):
    """레퍼런스 오디오 전사만 수행 (ref_audio_text write-back용)."""
    ref_audio = body.get("ref_audio_path", "")
    if not ref_audio or not Path(ref_audio).exists():
        return JSONResponse({"success": False, "error": "오디오 없음"}, status_code=400)

    _touch()

    def _run():
        w = _load_whisper()
        return w.transcribe(ref_audio, language="ko")["text"]

    loop = asyncio.get_event_loop()
    text = await loop.run_in_executor(None, _run)
    _touch()
    return {"success": True, "text": text}


@app.post("/unload")
async def unload():
    """수동 언로드 (필요 시 즉시 메모리 해제)."""
    _unload_models()
    return {"success": True, "message": "모델 언로드 완료"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=15002)
