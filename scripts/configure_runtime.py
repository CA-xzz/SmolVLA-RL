"""Configure the copied LIBERO assets and local NVIDIA EGL libraries."""
from pathlib import Path
import json
import yaml

root = Path(__file__).resolve().parents[1]
if (root / "vendor/LIBERO").exists() and not (root / "vendor/libero").exists():
    (root / "vendor/LIBERO").rename(root / "vendor/libero")
libero = root / "vendor/libero/libero"
assert (libero / "assets/scenes").is_dir(), "Run scripts/setup.sh to install LIBERO and its assets first"
config = {"benchmark_root": str(libero), "bddl_files": str(libero / "bddl_files"),
          "init_states": str(libero / "init_files"), "assets": str(libero / "assets"),
          "datasets": str(root / "datasets")}
(root / ".cache/libero").mkdir(parents=True, exist_ok=True)
(root / ".cache/libero/config.yaml").write_text(yaml.safe_dump(config))
egl = root / ".cache/nvidia/10_nvidia.json"
if egl.exists():
    value = json.loads(egl.read_text())
    value["ICD"]["library_path"] = str(root / ".cache/nvidia/lib/libEGL_nvidia.so.0")
    egl.write_text(json.dumps(value, indent=2))
print(json.dumps(config, indent=2))
