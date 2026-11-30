# -*- coding: utf-8 -*-
"""Local Libra-TTS HTTP worker using the existing CUDA runtime without dependency upgrades."""
from __future__ import annotations

import io
import os
import re
import sys
import traceback
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

SERVICE_VERSION = "2026-11-29.4-libra-cpu-fallback"
PORT = int(os.environ.get("LIBRA_PORT", "5018"))
APP_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = APP_ROOT / "libra_models"
app = FastAPI(title="Libra-TTS", version=SERVICE_VERSION)
tts = None
backend_name = "unloaded"
load_error = None


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str = "nina"
    style: str | None = None
    pace: str | None = None
    seed: int = 0


@app.on_event("startup")
def load_model():
    global tts, backend_name, load_error
    try:
        from libra_tts import LibraTTS
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except ImportError:
            has_cuda = False
        backend_name = "cuda" if has_cuda else "onnx"
        tts = LibraTTS(model=str(MODEL_DIR), backend=backend_name, batch_size=32, compile=False)
        load_error = None
        print(f"Libra-TTS ready: backend={backend_name}, voices={','.join(tts.voices)}", flush=True)
    except Exception as exc:
        load_error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()


@app.get("/health")
def health():
    return {
        "service": "libra_tts",
        "service_version": SERVICE_VERSION,
        "model_loaded": tts is not None,
        "backend": backend_name,
        "error": load_error,
    }


@app.post("/synthesize")
def synthesize(body: SynthesizeRequest):
    if tts is None:
        raise HTTPException(status_code=503, detail=load_error or "Libra-TTS model is not loaded")
    if body.voice not in tts.voices:
        raise HTTPException(status_code=400, detail=f"Unknown voice: {body.voice}")
    if body.style and body.style not in tts.styles:
        raise HTTPException(status_code=400, detail=f"Unknown style: {body.style}")
    if body.pace and body.pace not in tts.cfg.paces:
        raise HTTPException(status_code=400, detail=f"Unknown pace: {body.pace}")
    try:
        import soundfile as sf
        audio = tts.synthesize(
            re.sub(r"\+(?=[А-Яа-яЁё])", "", body.text), voice=body.voice, lang="ru",
            style=body.style or None, pace=body.pace or None, seed=body.seed,
        )
        if audio.size == 0:
            raise ValueError("Libra-TTS returned empty audio")
        output = io.BytesIO()
        sf.write(output, audio, tts.sample_rate, format="WAV", subtype="PCM_16")
        return Response(output.getvalue(), media_type="audio/wav")
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
