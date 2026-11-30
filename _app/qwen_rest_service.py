"""Native Windows Qwen3-TTS CustomVoice service, installed by install.bat qwen."""
import io
import json
import os
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel, Field

SERVICE_VERSION = '2026-11-22.2-restrained-prosody'
ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title='Qwen3-TTS local', version=SERVICE_VERSION)
_model = None
_device = None
_lock = threading.Lock()


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    speaker: str = 'Ryan'
    language: str = 'Russian'
    instruct: str = Field(default='', max_length=2000)
    seed: int = Field(default=42, ge=0, le=2147483647)
    temperature: float = Field(default=0.9, gt=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    repetition_penalty: float = Field(default=1.05, ge=1, le=2)


def load_model():
    global _model, _device
    if _model is None:
        import torch
        from qwen_tts import Qwen3TTSModel
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        _device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        marker = ROOT / 'model_cache' / 'qwen3_tts_install.json'
        model_path = json.loads(marker.read_text(encoding='utf-8'))['model_path'] if marker.exists() else 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice'
        print(f'Loading Qwen3-TTS on {_device}: {model_path}', flush=True)
        _model = Qwen3TTSModel.from_pretrained(model_path, device_map=_device,
            dtype=torch.bfloat16 if _device.startswith('cuda') else torch.float32,
            attn_implementation='sdpa', local_files_only=True)
    return _model


@app.get('/health')
def health():
    return {'service': 'qwen3_tts', 'service_version': SERVICE_VERSION,
            'model_loaded': _model is not None, 'device': _device,
            'capabilities': ['instruct', 'seed', 'temperature', 'top_p', 'repetition_penalty']}


@app.post('/synthesize')
def synthesize(request: SynthesisRequest):
    import soundfile as sf
    import torch
    with _lock:
        model = load_model()
        # Use a request-local generator so concurrent/global framework RNG state
        # cannot leak between chunks or unrelated model calls.
        generator = torch.Generator(device=_device).manual_seed(request.seed)
        wavs, sr = model.generate_custom_voice(text=request.text,
            language=request.language, speaker=request.speaker,
            instruct=request.instruct or None, non_streaming_mode=True,
            max_new_tokens=2048, do_sample=True, temperature=request.temperature,
            top_p=request.top_p, repetition_penalty=request.repetition_penalty,
            generator=generator)
        data = io.BytesIO()
        sf.write(data, wavs[0], sr, format='WAV', subtype='PCM_16')
        print(f'Qwen: {len(request.text)} chars -> {len(wavs[0])/sr:.1f}s, {_device}', flush=True)
        return Response(data.getvalue(), media_type='audio/wav')


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=int(os.environ.get('QWEN_PORT', '5017')))
