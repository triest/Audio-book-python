"""Install the pinned Mat-TTS v2 model and its runtime assets."""
import hashlib
import os
import subprocess
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "mat_tts_v2_models"
REVISION = "0a5d8bd3cd4585dffb8acfc9102999bfaebe7355"
SHA256 = "95d8eb426c22f22277f725b652f2796a6f034a73258bb978e6c90b6647bbaa3c"
files = ["infer.py", "config.json", "LICENSE", "weights/voice_prior_gmm.npz",
         "ncm_tts/__init__.py", "ncm_tts/blocks.py", "ncm_tts/cfm.py",
         "ncm_tts/model.py", "ncm_tts/phonemizer.py", "ncm_tts/quantize.py",
         "ncm_tts/speaker.py"]
for name in files:
    destination = MODEL / name
    if destination.is_file():
        continue
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".download")
    subprocess.run(["curl.exe", "-fL", "--retry", "3", "-o", str(temporary),
        f"https://huggingface.co/matreek/mat-tts-v2/resolve/{REVISION}/{name}"], check=True)
    temporary.replace(destination)
target = MODEL / "weights/int8.safetensors"
target.parent.mkdir(parents=True, exist_ok=True)
def valid(path):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == SHA256

if not valid(target):
    temporary = target.with_suffix(".download")
    subprocess.run(["curl.exe", "-fL", "--retry", "3", "-o", str(temporary),
        f"https://huggingface.co/matreek/mat-tts-v2/resolve/{REVISION}/weights/int8.safetensors"], check=True)
    if not valid(temporary):
        raise RuntimeError("Mat-TTS weight checksum mismatch")
    temporary.replace(target)

snapshot_download("charactr/vocos-mel-24khz", allow_patterns=["config.yaml", "pytorch_model.bin"])
from ruaccent import RUAccent
RUAccent().load(omograph_model_size="turbo3.1", device="CPU")
print("Mat-TTS v2 model and runtime assets ready.")
