# -*- coding: utf-8 -*-
"""Local worker for the Russian Qwen3-TTS Base + Stress-CF checkpoint."""
from __future__ import annotations

import os, sys, types, traceback, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / ".venv_qwen_ru_stress" / "Lib" / "site-packages"
if not PKG.exists(): PKG=ROOT/".venv_test_qwen_stress"/"Lib"/"site-packages"
TORCH = ROOT / ".venv_voxcpm" / "Lib" / "site-packages"
# Import the CUDA runtime from the service interpreter before adding the
# pinned Transformers 4.57 path; otherwise the newer VoxCPM Transformers wins
# and is incompatible with this Qwen model package.
import torch
sys.path.insert(0, str(PKG))
if os.name == "nt" and (TORCH / "torch" / "lib").is_dir():
    os.environ["PATH"] = str(TORCH / "torch" / "lib") + os.pathsep + os.environ.get("PATH", "")
    _dll = os.add_dll_directory(str(TORCH / "torch" / "lib"))

# The upstream package calls SoX only to peak-normalize the voice reference.
# Reproduce that local operation in memory; no external executable required.
sox = types.ModuleType("sox")
class _Transformer:
    def norm(self, db_level=-6): self.target = 10 ** (db_level / 20)
    def build_array(self, input_array, sample_rate_in=16000):
        import numpy as np
        data = np.asarray(input_array, dtype=np.float32)
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        return data * (self.target / peak) if peak else data
sox.Transformer = _Transformer
sys.modules.setdefault("sox", sox)

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from qwen_tts import Qwen3TTSModel

SERVICE_VERSION = "2026-12-01.4-ru-stress-short-audio-retry-cpu-fallback"
PORT = int(os.environ.get("QWEN_RU_STRESS_PORT", "5021"))
MODEL_DIR = ROOT / "qwen3_tts_ru_stress_models"
if not MODEL_DIR.exists(): MODEL_DIR=ROOT/"_dev"/"preface_test_models"/"qwen3-tts-ru-stress-cf"
app = FastAPI(title="Qwen Ru-Stress-CF", version=SERVICE_VERSION)
model = None
device = "unloaded"
load_error = None
_prompt_cache = {}
_synthesis_lock = threading.Lock()
_active_seed = None

class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1400)
    reference_audio: str = Field(min_length=1)
    reference_text: str = Field(min_length=1, max_length=1000)
    seed: int = 42

@app.on_event("startup")
def load_model():
    global model, device, load_error
    try:
        if torch.cuda.is_available():
            model = Qwen3TTSModel.from_pretrained(str(MODEL_DIR), device_map="cuda:0", dtype=torch.bfloat16)
            device = torch.cuda.get_device_name(0)
        else:
            model = Qwen3TTSModel.from_pretrained(str(MODEL_DIR), device_map="cpu", dtype=torch.float32)
            device = "cpu"
        load_error = None
        print(f"Qwen Ru-Stress-CF loaded on {device}", flush=True)
    except Exception as exc:
        load_error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

@app.get("/health")
def health():
    return {"service":"qwen_ru_stress", "service_version":SERVICE_VERSION,
            "model_loaded":model is not None, "backend":device, "error":load_error}

@app.post("/synthesize")
def synthesize(body: SynthesizeRequest):
    global _active_seed
    if model is None:
        raise HTTPException(503, load_error or "Qwen model is not loaded")
    ref = Path(body.reference_audio).expanduser().resolve()
    if not ref.is_file(): raise HTTPException(400, "Reference audio file does not exist")
    try:
        key=(str(ref),ref.stat().st_mtime_ns,ref.stat().st_size,body.reference_text)
        with _synthesis_lock:
            if _active_seed != body.seed:
                torch.manual_seed(body.seed)
                torch.cuda.manual_seed_all(body.seed)
                _active_seed=body.seed
            prompt=_prompt_cache.get(key)
            if prompt is None:
                prompt=model.create_voice_clone_prompt(ref_audio=str(ref),ref_text=body.reference_text)
                _prompt_cache.clear(); _prompt_cache[key]=prompt
        # Split at clause/sentence boundaries so generation limits never cut
        # through a phrase. Reuse the same prompt and sampling settings.
        import re
        sentences = [x.strip() for x in re.split(r"(?<=[.!?…;:])\s+|\n+", body.text) if x.strip()]
        chunks = []
        for sentence in sentences:
            if len(sentence) <= 120:
                chunks.append(sentence); continue
            clauses = re.split(r"(?<=[,;:—])\s+", sentence)
            current = ""
            for clause in clauses:
                if current and len(current) + len(clause) + 1 > 120:
                    chunks.append(current); current = clause
                else:
                    current = (current + " " + clause).strip()
            if current: chunks.append(current)
        if not chunks: chunks = [body.text.strip()]
        outputs = []
        for part in chunks:
            cap = max(80, int(len(part) * 1.45 + 48))
            with _synthesis_lock:
                wavs, sr = model.generate_voice_clone(
                text=part, language="Russian", voice_clone_prompt=prompt,
                do_sample=True, top_k=50, top_p=1.0, temperature=0.8,
                subtalker_dosample=True, subtalker_top_k=50,
                subtalker_top_p=1.0, subtalker_temperature=0.8,
                non_streaming_mode=False, max_new_tokens=cap,
                )
            audio_part=np.asarray(wavs[0],dtype=np.float32)
            min_seconds=max(0.8,len(part)/22.0) if len(part)>=30 else 0.0
            if len(audio_part)/sr < min_seconds:
                retry_cap=min(360,max(cap+64,int(cap*1.6)))
                print(f"Short Qwen chunk ({len(part)} chars -> {len(audio_part)/sr:.2f}s); retry with {retry_cap} tokens",flush=True)
                with _synthesis_lock:
                    wavs,sr=model.generate_voice_clone(
                        text=part,language="Russian",voice_clone_prompt=prompt,
                        do_sample=True,top_k=50,top_p=1.0,temperature=0.75,
                        subtalker_dosample=True,subtalker_top_k=50,
                        subtalker_top_p=1.0,subtalker_temperature=0.75,
                        non_streaming_mode=False,max_new_tokens=retry_cap)
                audio_part=np.asarray(wavs[0],dtype=np.float32)
                if len(audio_part)/sr < min_seconds:
                    raise RuntimeError(f"Qwen generated only {len(audio_part)/sr:.2f}s for {len(part)} characters after retry; refusing a truncated chunk")
            print(f"Qwen chunk ok: {len(part)} chars, {len(audio_part)/sr:.2f}s, cap={cap}",flush=True)
            outputs.append(audio_part)
        gap = np.zeros(int(sr * 0.16), dtype=np.float32)
        audio = np.concatenate([item for i, part in enumerate(outputs)
                                for item in ((part, gap) if i < len(outputs)-1 else (part,))])
        buf = __import__("io").BytesIO()
        sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
        return Response(buf.getvalue(), media_type="audio/wav")
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Qwen Ru-Stress-CF synthesis failed: {exc}") from exc

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
