"""F5-TTS FastAPI 데몬 — port 15003.

시작: conda run -n f5tts uvicorn f5_server:app --host 0.0.0.0 --port 15003

- 모델 lazy 로딩: 첫 /infer 요청 시 로드 (서버 시작 시 즉시 로드 안 함)
- 아이들 타임아웃: 마지막 요청 후 IDLE_TIMEOUT_SEC(기본 180초) 경과 시 자동 언로드
  환경변수 F5_IDLE_TIMEOUT 으로 오버라이드
- MPS 완전 지원 (자동 감지)
- ref_text 없으면 Whisper 전사 후 transcribed_ref_text 반환 (CineBot DB write-back)
"""
from __future__ import annotations

import asyncio
import gc
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import soundfile as sf
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("f5_server")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_THIS_DIR = Path(__file__).parent
_CACHE_DIR = _THIS_DIR / "cache" / "f5"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── 아이들 타임아웃 ────────────────────────────────────────────────────────────
_IDLE_TIMEOUT_SEC = int(os.environ.get("F5_IDLE_TIMEOUT", "180"))
_IDLE_CHECK_INTERVAL = 15

# ── 모델 상태 ─────────────────────────────────────────────────────────────────
_tts_model = None
_whisper_model = None
_state_lock = threading.RLock()
_last_used_at: float = 0.0
_active_requests: int = 0
_idle_thread_started = False

app = FastAPI(title="F5-TTS Daemon")


# ── 디바이스 감지 ──────────────────────────────────────────────────────────────

def _detect_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


# ── 모델 관리 ─────────────────────────────────────────────────────────────────

def _touch():
    global _last_used_at, _idle_thread_started
    with _state_lock:
        _last_used_at = time.time()
        if not _idle_thread_started:
            _idle_thread_started = True
            t = threading.Thread(target=_idle_watcher, name="f5-idle", daemon=True)
            t.start()


def _idle_watcher():
    while True:
        try:
            time.sleep(_IDLE_CHECK_INTERVAL)
            with _state_lock:
                if _active_requests > 0:
                    continue
                if _tts_model is None and _whisper_model is None:
                    continue
                idle_for = time.time() - _last_used_at
                if idle_for < _IDLE_TIMEOUT_SEC:
                    continue
            logger.info(f"[F5-TTS] idle {idle_for:.0f}s > {_IDLE_TIMEOUT_SEC}s — 모델 언로드")
            _unload_models()
        except Exception as e:
            logger.warning(f"[F5-TTS] idle watcher 예외: {e}")


def _unload_models():
    global _tts_model, _whisper_model
    with _state_lock:
        if _tts_model is not None:
            logger.info("[F5-TTS] 모델 언로드")
            _tts_model = None
        if _whisper_model is not None:
            logger.info("[F5-TTS] Whisper 언로드")
            _whisper_model = None
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _load_f5():
    global _tts_model
    with _state_lock:
        if _tts_model is not None:
            return _tts_model
    device = _detect_device()
    logger.info(f"F5-TTS 모델 로딩 (device={device})")
    from f5_tts.api import F5TTS
    m = F5TTS(device=device)
    with _state_lock:
        _tts_model = m
    logger.info("F5-TTS 로딩 완료")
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
        loaded = _tts_model is not None
        idle_for = round(time.time() - _last_used_at, 0) if _last_used_at else None
    device = _detect_device()
    return {
        "status": "ok",
        "model_loaded": loaded,
        "device": device,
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

    out_path = req.output_path or str(_CACHE_DIR / f"f5_{uuid.uuid4().hex[:8]}.wav")
    _touch()

    with _state_lock:
        _active_requests += 1

    start = time.time()

    def _run():
        model = _load_f5()
        _touch()

        ref_text = req.ref_text.strip()
        transcribed_text = None
        if not ref_text:
            w = _load_whisper()
            ref_text = w.transcribe(str(ref_audio), language="ko")["text"]
            transcribed_text = ref_text
            logger.info(f"Whisper 전사: {ref_text[:50]}...")

        wav, sr, _ = model.infer(
            ref_file=str(ref_audio),
            ref_text=ref_text,
            gen_text=req.text,
            speed=req.speed,
        )
        sf.write(out_path, wav, sr)

        duration = len(wav) / sr
        return {
            "success": True,
            "output_path": out_path,
            "duration": round(duration, 2),
            "sr": sr,
            "transcribed_ref_text": transcribed_text,
        }

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, _run)
        result["processing_time"] = round(time.time() - start, 1)
        _touch()
        logger.info(f"[F5-TTS] 완료: {out_path} ({result['duration']}초, {result['processing_time']}s)")
        return result
    except Exception as e:
        logger.error(f"[F5-TTS] 오류: {e}", exc_info=True)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        with _state_lock:
            _active_requests -= 1


@app.post("/transcribe")
async def transcribe(body: dict):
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
    """수동 언로드 (즉시 메모리 해제)."""
    _unload_models()
    return {"success": True, "message": "모델 언로드 완료"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=15003)
