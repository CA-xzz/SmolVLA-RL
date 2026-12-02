"""Download the pinned LIBERO assets into the project-local package."""
import json
from pathlib import Path


def main():
    from huggingface_hub import snapshot_download

    root = Path(__file__).resolve().parents[1]
    package = root / "vendor/libero/libero"
    if not (package / "bddl_files").is_dir():
        raise FileNotFoundError("Install rlinf-libero into vendor/ or set LIBERO_SOURCE before setup")
    assets = package / "assets"
    if (assets / "scenes").is_dir():
        print(f"Using existing LIBERO assets: {assets}")
        return
    lock = json.loads((root / "upstream.lock.json").read_text())["libero"]
    snapshot_download(
        repo_id=lock["assets_repository"],
        repo_type="dataset",
        revision=lock["assets_revision"],
        local_dir=assets,
    )
    if not (assets / "scenes").is_dir():
        raise FileNotFoundError(f"Downloaded assets do not contain scenes/: {assets}")
    print(f"LIBERO assets ready: {assets}")


if __name__ == "__main__":
    main()
