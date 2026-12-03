# -*- coding: utf-8 -*-
"""Local Supertonic-3 HTTP worker with CUDAExecutionProvider when available."""
from __future__ import annotations

import io
import os
import re
import traceback
from pathlib import Path

# ONNX Runtime's CUDA provider on Windows needs CUDA and cuDNN DLLs discoverable
# before an InferenceSession is created. Reuse the already-installed PyTorch
# CUDA runtime instead of adding or replacing the app's CUDA stack.
APP_ROOT = Path(__file__).resolve().parents[1]
_DLL_HANDLES = []
if os.name == "nt":
    for _torch_lib in (
        APP_ROOT / ".venv_cosyvoice" / "Lib" / "site-packages" / "torch" / "lib",
        APP_ROOT / ".venv" / "Lib" / "site-packages" / "torch" / "lib",
    ):
        if _torch_lib.is_dir():
            os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
            _DLL_HANDLES.append(os.add_dll_directory(str(_torch_lib)))

import numpy as np
import onnxruntime as ort
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

SERVICE_VERSION = "2026-12-03.3-supertonic3-quote-normalization"
PORT = int(os.environ.get("SUPERTONIC3_PORT", "5019"))
MODEL_DIR = APP_ROOT / "supertonic3_models"
app = FastAPI(title="Supertonic 3", version=SERVICE_VERSION)
tts = None
backend_name = "unloaded"
load_error = None
voice_names = ("F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5")


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str = "F3"
    speed: float = Field(default=1.05, ge=0.7, le=2.0)
    steps: int = Field(default=8, ge=5, le=12)


@app.on_event("startup")
def load_model():
    global tts, backend_name, load_error
    try:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        try:
            runtime_tag = (MODEL_DIR / ".runtime").read_text(encoding="ascii").strip()
        except OSError:
            runtime_tag = ""
        gpu_required = runtime_tag.endswith(",cuda")
        from supertonic import loader
        available = ort.get_available_providers()
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"])
        # The archived SDK defaults to CPU. Configure its ONNX loader before
        # creating sessions so CUDA is selected automatically on GPU systems.
        loader.DEFAULT_ONNX_PROVIDERS = providers
        from supertonic import TTS
        if not (MODEL_DIR / "onnx" / "tts.json").is_file():
            raise FileNotFoundError(f"Supertonic-3 model is missing under {MODEL_DIR}; run install.bat supertonic")
        tts = TTS(model="supertonic-3", model_dir=MODEL_DIR, auto_download=False)
        sessions = (tts.model.dp_ort, tts.model.text_enc_ort, tts.model.vector_est_ort, tts.model.vocoder_ort)
        used_by_session = [session.get_providers() for session in sessions]
        backend_name = "cuda" if all("CUDAExecutionProvider" in used for used in used_by_session) else "cpu"
        if gpu_required and backend_name != "cuda":
            raise RuntimeError(f"CUDA was available during install but ONNX sessions did not load CUDA: {used_by_session}")
        load_error = None
        print(f"Supertonic 3 ready: backend={backend_name}, providers={used_by_session}, voices={','.join(tts.voice_style_names)}", flush=True)
    except Exception as exc:
        load_error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()


@app.get("/health")
def health():
    return {
        "service": "supertonic3",
        "service_version": SERVICE_VERSION,
        "model_loaded": tts is not None,
        "backend": backend_name,
        "error": load_error,
    }


@app.post("/synthesize")
def synthesize(body: SynthesizeRequest):
    if tts is None:
        raise HTTPException(status_code=503, detail=load_error or "Supertonic 3 is not loaded")
    if body.voice not in tts.voice_style_names:
        raise HTTPException(status_code=400, detail=f"Unknown voice: {body.voice}")
    try:
        # Preserve project stress marks by converting the preceding '+' to a
        # combining acute accent after its vowel. Supertonic's Unicode
        # frontend accepts combining marks; deleting '+' silently lost stress.
        clean_text = re.sub(
            r"\+([АЕИОУЫЭЮЯаеёиоуыэюя])",
            lambda match: match.group(1) + "\u0301",
            body.text,
        )
        # Supertonic's bundled Unicode table accepts the common curly quotes
        # but omits low quotes used by FB2 exports (e.g. „…“). Normalize them
        # so a single unsupported glyph cannot abort an otherwise valid chapter.
        clean_text = clean_text.translate(str.maketrans({
            "„": '"', "‟": '"', "‚": "'", "‛": "'",
            "«": '"', "»": '"', "‹": "'", "›": "'",
        }))
        wav, _duration = tts.synthesize(
            clean_text,
            voice_style=tts.get_voice_style(body.voice),
            total_steps=body.steps,
            speed=body.speed,
            max_chunk_length=300,
            silence_duration=0.3,
            lang="ru",
        )
        audio = np.asarray(wav, dtype=np.float32)
        if audio.ndim == 2:
            audio = audio[0]
        if audio.size == 0:
            raise ValueError("Supertonic 3 returned empty audio")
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
