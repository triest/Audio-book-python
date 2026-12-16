"""Copy the matching local CUDA runtime when it is already installed."""
import importlib.metadata
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

root = Path(__file__).resolve().parents[2]
source = root / ".venv_voxcpm" / "Lib" / "site-packages"
target = Path(sysconfig.get_path("purelib"))
info = source / "torch-2.11.0+cu126.dist-info"
if sys.version_info[:2] != (3, 11) or not info.is_dir() or not (source / "torch/lib/torch_cuda.dll").is_file():
    sys.exit(2)
if (target / info.name).is_dir() and (target / "torch/lib/torch_cuda.dll").is_file():
    sys.exit(0)
try:
    for name in ("torch", "torchgen", "functorch"):
        if (source / name).is_dir():
            result = subprocess.run(["robocopy", str(source / name), str(target / name),
                "/E", "/MT:16", "/J", "/XD", "__pycache__", "/NFL", "/NDL",
                "/NJH", "/NJS", "/NP"], capture_output=True)
            if result.returncode >= 8:
                raise OSError(f"robocopy failed with code {result.returncode}")
    shutil.copytree(info, target / info.name, dirs_exist_ok=True)
    print("Reused local torch 2.11.0+cu126 runtime.")
except OSError as exc:
    print(f"Unable to copy local torch: {exc}", file=sys.stderr)
    sys.exit(2)
