"""Called only by install.bat: cache Qwen weights and record their local snapshot."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[2]
snapshot = snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice')
# The packaged model contains its speech_tokenizer subdirectory.
marker = root / 'model_cache' / 'qwen3_tts_install.json'
marker.parent.mkdir(exist_ok=True)
marker.write_text(json.dumps({'model_path': snapshot}, indent=2), encoding='utf-8')
print('Qwen model ready:', snapshot, flush=True)
