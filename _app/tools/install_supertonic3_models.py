"""Download the pinned Supertonic-3 ONNX weights and built-in voice styles."""
from pathlib import Path
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
snapshot_download(
    repo_id="supertone-oss-archive/supertonic-3",
    revision="aafc6e32416a594460b32413efc49d7fe4ce6d46",
    local_dir=ROOT / "supertonic3_models",
    max_workers=3,
    allow_patterns=["onnx/*", "voice_styles/*.json"],
)
required = [
    "onnx/tts.json", "onnx/unicode_indexer.json",
    "onnx/duration_predictor.onnx", "onnx/text_encoder.onnx",
    "onnx/vector_estimator.onnx", "onnx/vocoder.onnx",
]
missing = [name for name in required if not (ROOT / "supertonic3_models" / name).is_file()]
if missing:
    raise SystemExit(f"Supertonic-3 model is incomplete; missing: {', '.join(missing)}")
styles = list((ROOT / "supertonic3_models" / "voice_styles").glob("*.json"))
if len(styles) < 10:
    raise SystemExit(f"Supertonic-3 expected 10 built-in voices; found {len(styles)}")
print(f"Supertonic-3 model ready in {ROOT / 'supertonic3_models'} ({len(styles)} voices)")
