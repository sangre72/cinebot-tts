"""F5-TTS FastAPI 데몬 — port 15003.

시작: conda run -n f5tts uvicorn f5_server:app --host 0.0.0.0 --port 15003

모델 1회 로딩 후 재로딩 없음.
MPS 완전 지원 (F5-TTS는 MPS에서 정상 동작).
ref_text 없으면 Whisper 전사 후 응답에 포함.
"""
from __future__ import annotations

import asyncio
import logging
import os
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

app = FastAPI(title="F5-TTS Daemon")

_tts_model = None
_whisper_model = None
_model_lock = asyncio.Lock()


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


def _load_f5():
    global _tts_model
    if _tts_model is not None:
        return _tts_model
    device = _detect_device()
    logger.info(f"F5-TTS 모델 로딩 (device={device})")
    from f5_tts.api import F5TTS
    _tts_model = F5TTS(device=device)
    logger.info("F5-TTS 로딩 완료")
    return _tts_model


def _load_whisper():
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model
    import whisper
    logger.info("Whisper base 모델 로딩")
    _whisper_model = whisper.load_model("base")
    logger.info("Whisper 로딩 완료")
    return _whisper_model


@app.on_event("startup")
async def _startup():
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _load_f5)


class InferRequest(BaseModel):
    text: str
    ref_audio_path: str
    ref_text: str = ""
    speed: float = 0.88
    output_path: Optional[str] = None


@app.get("/health")
async def health():
    device = _detect_device()
    return {"status": "ok", "model_loaded": _tts_model is not None, "device": device}


@app.post("/infer")
async def infer(req: InferRequest):
    ref_audio = Path(req.ref_audio_path)
    if not ref_audio.exists():
        return JSONResponse({"success": False, "error": f"레퍼런스 오디오 없음: {req.ref_audio_path}"}, status_code=400)

    out_path = req.output_path or str(_CACHE_DIR / f"f5_{uuid.uuid4().hex[:8]}.wav")
    start = time.time()

    def _run():
        model = _load_f5()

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
        logger.info(f"[F5-TTS] 완료: {out_path} ({result['duration']}초, {result['processing_time']}s)")
        return result
    except Exception as e:
        logger.error(f"[F5-TTS] 오류: {e}", exc_info=True)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.post("/transcribe")
async def transcribe(body: dict):
    ref_audio = body.get("ref_audio_path", "")
    if not ref_audio or not Path(ref_audio).exists():
        return JSONResponse({"success": False, "error": "오디오 없음"}, status_code=400)

    def _run():
        w = _load_whisper()
        return w.transcribe(ref_audio, language="ko")["text"]

    loop = asyncio.get_event_loop()
    text = await loop.run_in_executor(None, _run)
    return {"success": True, "text": text}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=15003)
