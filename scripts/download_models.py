from pathlib import Path
import json
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
lock_path = root / "upstream.lock.json"
lock = json.loads(lock_path.read_text())
for repo, entry in lock["models"].items():
    snapshot_download(repo, revision=entry["revision"], local_dir=root / entry["path"],
                      allow_patterns=entry.get("allow_patterns"))
