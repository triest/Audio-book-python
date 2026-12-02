# -*- coding: utf-8 -*-
"""KittenTTS 2 Mini worker with explicit Russian stress-to-IPA conversion."""
from __future__ import annotations
import json, os, re, sys, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / ".venv_kitten_mini" / "Lib" / "site-packages"
if not PKG.exists(): PKG=ROOT/".venv_test_kitten_mini"/"Lib"/"site-packages"
TORCH = ROOT / ".venv_voxcpm" / "Lib" / "site-packages"
# Load the existing CUDA Torch before adding Kitten's package directory. The
# test venv may contain a CPU Torch; only its Kitten modules should take part.
import torch
sys.path.insert(0, str(PKG))
if os.name == "nt" and (TORCH / "torch" / "lib").is_dir():
    os.environ["PATH"] = str(TORCH / "torch" / "lib") + os.pathsep + os.environ.get("PATH", "")
    _dll = os.add_dll_directory(str(TORCH / "torch" / "lib"))

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from phonemizer.separator import Separator
from kittenml.repo import resolve_repo
from kittenml.kittentts2_tiny.frontend import Frontend, MAX_PHON, phonemize_v1, phonemize_v2
from kittenml.kittentts2_tiny.model import KittenTTS2Tiny, GAP_S

SERVICE_VERSION = "2026-12-01.2-ipa-stress-cpu-fallback"
PORT = int(os.environ.get("KITTEN_MINI_PORT", "5020"))
MODEL_DIR = ROOT / "kitten_tts_2_mini_models"
if not MODEL_DIR.exists(): MODEL_DIR=ROOT/"_dev"/"preface_test_models"/"kitten-tts-2-mini"
VOWELS = set("аеёиоуыэюя")
IPA_VOWELS = set("aeiouyɐɑɒæɛəɚɜɪɨɵœøʊʌɤɯɶ")
WORD_RE = re.compile(r"(?u)[\w\u0301]+(?:-[\w\u0301]+)*")
SENT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
app = FastAPI(title="KittenTTS 2 Mini", version=SERVICE_VERSION)
tts = frontend = None
device = "unloaded"
load_error = None

class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str = "Anastasia"
    speed: float = Field(default=1.0, ge=0.7, le=1.3)

def _phonemize(text: str):
    g2p = frontend.g2p("ru")
    sep = Separator(phone="", syllable="", word=" | ")
    chunks = []
    for sentence in SENT_RE.split(text):
        if not sentence.strip(): continue
        raw = g2p.g2p.backend.phonemize([sentence], separator=sep, strip=True)[0]
        for old, new in g2p.g2p.e2m: raw = raw.replace(old, new)
        raw = raw.replace("^", "").replace("«", "(").replace("»", ")")
        for a,b in phonemize_v1.FOLD.items(): raw = raw.replace(a,b)
        for a,b in phonemize_v2.FOLD_EXTRA.items(): raw = raw.replace(a,b)
        phones = [p for p in raw.split(" | ") if any(c.isalpha() for c in p)]
        words = WORD_RE.findall(sentence)
        if len(words) != len(phones):
            raise ValueError(f"Kitten phoneme alignment mismatch ({len(words)} words, {len(phones)} tokens): {sentence[:80]}")
        for i,(word,phone) in enumerate(zip(words,phones)):
            if "\u0301" not in word: continue
            target = sum(ch in VOWELS for ch in word.split("\u0301",1)[0].lower())
            isolated = g2p(word.replace("\u0301","")).phonemes.replace("ˈ","").replace("ˌ","")
            vowels = [j for j,ch in enumerate(isolated) if ch in IPA_VOWELS]
            if target < 1 or target > len(vowels): raise ValueError(f"Cannot map stress for {word}")
            pos = vowels[target-1]
            forced = isolated[:pos] + "ˈ" + isolated[pos:]
            letters = [j for j,ch in enumerate(phone) if ch.isalpha()]
            prefix = phone[:letters[0]] if letters else ""
            suffix = phone[letters[-1]+1:] if letters else ""
            phones[i] = prefix + forced + suffix
        text_phon = " ".join(phones).strip()
        while len(text_phon) > MAX_PHON:
            cut = text_phon.rfind(" ",0,MAX_PHON)
            cut = cut if cut > 0 else MAX_PHON
            chunks.append(text_phon[:cut]); text_phon=text_phon[cut:].lstrip()
        if text_phon: chunks.append(text_phon)
    return chunks

@app.on_event("startup")
def load_model():
    global tts, frontend, device, load_error
    try:
        backend="cuda" if torch.cuda.is_available() else "cpu"
        local_dir, _, config = resolve_repo(str(MODEL_DIR), None)
        vocab = json.loads((MODEL_DIR / config["vocab"]).read_text(encoding="utf-8"))
        frontend = Frontend(config.get("phonemizer","v1"), vocab, MODEL_DIR / config["g2p_dir"])
        tts = KittenTTS2Tiny(local_dir, config, backend="torch", device=backend)
        device = torch.cuda.get_device_name() if backend=="cuda" else "cpu"
        load_error = None
        print(f"KittenTTS 2 Mini loaded on {device}", flush=True)
    except Exception as exc:
        load_error=f"{type(exc).__name__}: {exc}"; traceback.print_exc()

@app.get("/health")
def health(): return {"service":"kitten_mini","service_version":SERVICE_VERSION,"model_loaded":tts is not None,"backend":device,"error":load_error}

@app.post("/synthesize")
def synthesize(body:SynthesizeRequest):
    if tts is None: raise HTTPException(503,load_error or "Kitten is not loaded")
    try:
        lang,key=tts.resolve_voice(body.voice,"ru")
        phonetic_chunks=_phonemize(body.text)
        parts=[tts._chunk(lang,key,p,body.speed,keep_start=(i==0)) for i,p in enumerate(phonetic_chunks)]
        gap=np.zeros(int(GAP_S*tts.sample_rate),dtype=np.float32)
        audio=np.concatenate([x for i,p in enumerate(parts) for x in ((p,gap) if i<len(parts)-1 else (p,))])
        import io
        buf=io.BytesIO(); sf.write(buf,audio,tts.sample_rate,format="WAV",subtype="PCM_16")
        return Response(buf.getvalue(),media_type="audio/wav")
    except Exception as exc:
        traceback.print_exc(); raise HTTPException(500,f"Kitten Mini synthesis failed: {exc}") from exc

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=PORT,log_level="info")
