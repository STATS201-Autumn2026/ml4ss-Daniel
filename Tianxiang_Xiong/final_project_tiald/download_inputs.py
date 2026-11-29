"""Download pinned project inputs and/or the authors' single-task checkpoint.

Network access is required. Set HF_TOKEN if the repository becomes private.
Never paste a token into this file or a notebook.
"""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "DKU-STATS201-Autumn2026/Xinyu-Tianxiang-Shaoyu-tiald-script-fairness"
REVISION = "a1e59391c864ee72d7d126ac8faf1966b4077cca"
MODEL = "fgaim/tiroberta-abusiveness-detection"
MODEL_REVISION = "baa3af3aeec2d234799be5148d9b24ad8f3e833c"
FILES = {
    "train.csv": "7fccffaa11d48ecd38628c4f59929b6bb5808487d36b12b0aa4abc2b0077b4d2",
    "validation.csv": "fd1612838687b61fd36ca323b283adc323f1c8f44bfe8bfc625b86830f8936b4",
    "test.csv": "e092a835c8d70e98384b40d14047445134ec4e48df7bc8b07db3caccef4a3b8f",
}
MODEL_WEIGHT_SHA256 = "1d356eb585a7e31b907f8685b145c210d5f62c9132e39c405416413cf957c9b3"


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            value.update(b)
    return value.hexdigest()


def main(mode):
    from huggingface_hub import hf_hub_download, snapshot_download
    if mode in ["data", "all"]:
        folder = ROOT / "input"
        folder.mkdir(parents=True, exist_ok=True)
        receipts = []
        for name, expected in FILES.items():
            target = folder / name
            if not target.exists():
                cached = hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION)
                shutil.copyfile(cached, target)
            actual = sha(target)
            if actual != expected:
                raise ValueError(f"{name}: SHA mismatch. Preserve and inspect this file before replacing it.")
            receipts.append(dict(name=name, bytes=target.stat().st_size, sha256=actual))
        (folder / "download_receipt.json").write_text(json.dumps(dict(repository=REPO, revision=REVISION, files=receipts), indent=2), encoding="utf-8")
        print("Data hashes verified.")
    if mode in ["model", "all"]:
        destination = ROOT / "models" / "tiroberta"
        snapshot_download(MODEL, revision=MODEL_REVISION, local_dir=destination,
            allow_patterns=["config.json", "model.safetensors", "merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "README.md"])
        assert sha(destination / "model.safetensors") == MODEL_WEIGHT_SHA256
        (ROOT / "models" / "model_revision.json").write_text(json.dumps(dict(repository=MODEL, revision=MODEL_REVISION), indent=2), encoding="utf-8")
        print("Single-task model weights verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["data", "model", "all"], default="all")
    main(parser.parse_args().mode)
