"""Download the pinned Libra-TTS CUDA and ONNX model files."""
from pathlib import Path
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
runtime = sys.argv[1].lower() if len(sys.argv) > 1 else "cuda"
patterns = ["config.json", "tokenizer.json", "frontend/*"]
if runtime == "cuda":
    patterns += ["model.safetensors", "codec.safetensors"]
elif runtime == "onnx":
    patterns += ["onnx/*"]
else:
    raise SystemExit(f"Unknown Libra runtime: {runtime!r}")
snapshot_download(
    repo_id="Ekam/Libra-TTS",
    revision="a29b9e64155bffd08966f180502ca412cb358c92",
    local_dir=ROOT / "libra_models",
    max_workers=3,
    allow_patterns=patterns,
)
print(f"Libra-TTS model files ready in {ROOT / 'libra_models'}")
