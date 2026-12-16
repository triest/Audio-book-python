"""Local Mat-TTS v2 worker for Russian narration."""
import io
import os
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from mat_tts_text import normalize_mat_text

os.environ.setdefault("HF_HUB_OFFLINE", "1")
SERVICE_VERSION = "2026-12-16.5-mat-tts-v2"
PORT = int(os.environ.get("MAT_TTS_PORT", "5023"))
ROOT = Path(os.environ.get("MAT_TTS_ROOT", Path(__file__).resolve().parents[1]))
MODEL = Path(os.environ.get("MAT_TTS_MODEL_DIR", ROOT / "mat_tts_v2_models"))
REVISION = "0a5d8bd3cd4585dffb8acfc9102999bfaebe7355"
app = FastAPI(title="Mat-TTS v2")
_synth = None
_error = None
_lock = threading.Lock()


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    voice_seed: int = 5005
    gender: str = "female"


def _load():
    global _synth, _error
    if _synth is not None:
        return _synth
    with _lock:
        if _synth is None:
            try:
                import torch
                torch.set_num_threads(4)
                sys.path.insert(0, str(MODEL))
                from infer import NCMv31Synthesizer
                _synth = NCMv31Synthesizer.from_pretrained(
                    local_dir=MODEL, precision="int8", device="auto")
                _error = None
            except Exception as exc:
                _error = f"{type(exc).__name__}: {exc}"
                raise
    return _synth


@app.get("/health")
def health():
    return {"status": "ok", "service_version": SERVICE_VERSION,
            "model_loaded": _synth is not None, "lazy_load": True,
            "backend": str(_synth.device) if _synth is not None else "auto",
            "load_error": _error}


_inference_lock = threading.Lock()


@app.post("/synthesize")
def synthesize(request: SynthesisRequest):
    if request.gender not in ("female", "male", "any") or not request.text.strip():
        raise HTTPException(400, "Invalid text or gender")
    try:
        import soundfile as sf
        with _inference_lock:
            synth = _load()
            wav, _, _ = synth.synthesize(normalize_mat_text(request.text), voice_seed=request.voice_seed,
                gender=request.gender, style="neutral", n_candidates=2)
        output = io.BytesIO()
        sf.write(output, wav, 24000, format="WAV", subtype="PCM_16")
        return Response(output.getvalue(), media_type="audio/wav")
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT)
