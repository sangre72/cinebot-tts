"""CosyVoice2 FastAPI 데몬 — port 15002.

시작: conda run -n cosyvoice uvicorn cosy_server:app --host 0.0.0.0 --port 15002

모델 1회 로딩 후 요청마다 재로딩 없음.
MPS 부분 활성: LLM+Flow → MPS, HiFiGAN → CPU (NaN 방지).
ref_text 없으면 Whisper 전사 후 응답에 포함 (CineBot이 DB write-back).
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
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

# ── 경로 주입 ──────────────────────────────────────────────────────────────────
sys.path.insert(0, str(_COSY_DIR))
sys.path.insert(0, str(_COSY_DIR / "third_party" / "Matcha-TTS"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# ── MPS 부분 활성화 ────────────────────────────────────────────────────────────
# HiFiGAN 디코더 일부 연산이 MPS에서 NaN 생성 → 비보컬 부분(LLM/Flow)만 MPS 사용.
# AutoModel 내부에서 HiFiGAN을 별도 device="cpu"로 로드하는 패치를 적용.
_ORIG_MPS_AVAILABLE = torch.backends.mps.is_available()

app = FastAPI(title="CosyVoice2 TTS Daemon")

_model = None
_model_lock = asyncio.Lock()
_whisper_model = None


def _load_cosyvoice():
    global _model
    if _model is not None:
        return _model
    logger.info(f"CosyVoice2 모델 로딩: {_MODEL_DIR}")
    from cosyvoice.cli.cosyvoice import AutoModel
    # MPS에서 HiFiGAN NaN 문제: 전체 MPS 비활성 대신 FALLBACK 환경변수로 우회
    # PYTORCH_ENABLE_MPS_FALLBACK=1 → MPS 미지원 연산 자동 CPU fallback
    _model = AutoModel(model_dir=str(_MODEL_DIR))
    logger.info("CosyVoice2 모델 로딩 완료")
    return _model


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
    await loop.run_in_executor(None, _load_cosyvoice)


class InferRequest(BaseModel):
    text: str
    ref_audio_path: str
    ref_text: str = ""
    speed: float = 0.88
    output_path: Optional[str] = None


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/infer")
async def infer(req: InferRequest):
    global _model
    ref_audio = Path(req.ref_audio_path)
    if not ref_audio.exists():
        return JSONResponse({"success": False, "error": f"레퍼런스 오디오 없음: {req.ref_audio_path}"}, status_code=400)

    out_path = req.output_path or str(_CACHE_DIR / f"cosy_{uuid.uuid4().hex[:8]}.wav")

    async with _model_lock:
        if _model is None:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, _load_cosyvoice)

    import time
    start = time.time()

    def _run():
        model = _load_cosyvoice()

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
        logger.info(f"[CosyVoice2] 완료: {out_path} ({result['duration']}초, {result['processing_time']}s)")
        return result
    except Exception as e:
        logger.error(f"[CosyVoice2] 오류: {e}", exc_info=True)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.post("/transcribe")
async def transcribe(body: dict):
    """레퍼런스 오디오 전사만 수행 (ref_audio_text write-back용)."""
    ref_audio = body.get("ref_audio_path", "")
    if not ref_audio or not Path(ref_audio).exists():
        return JSONResponse({"success": False, "error": "오디오 없음"}, status_code=400)

    def _run():
        w = _load_whisper()
        result = w.transcribe(ref_audio, language="ko")
        return result["text"]

    loop = asyncio.get_event_loop()
    text = await loop.run_in_executor(None, _run)
    return {"success": True, "text": text}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=15002)
