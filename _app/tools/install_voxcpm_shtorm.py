"""Download the pinned Shtorm-VoxCPM2-RU checkpoint via install.bat."""
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "voxcpm_shtorm_models" / "Shtorm-VoxCPM2-RU"
REPOSITORY = "ArtShtorm/Shtorm-VoxCPM2-RU"
REVISION = "481ce519010efd9a110277400132429763fbdab1"

snapshot_download(
    repo_id=REPOSITORY,
    revision=REVISION,
    local_dir=MODEL_DIR,
    allow_patterns=(
        "audiovae.pth",
        "config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenization_voxcpm2.py",
        "tokenizer.json",
        "tokenizer_config.json",
    ),
)
required = ("audiovae.pth", "config.json", "model.safetensors", "tokenizer.json")
missing = [name for name in required if not (MODEL_DIR / name).is_file()]
if missing:
    raise SystemExit(f"Shtorm model snapshot is incomplete: {', '.join(missing)}")
print(f"Shtorm-VoxCPM2-RU {REVISION} ready in {MODEL_DIR}")
