"""将大于 2 GiB 的 GGUF 模型无损切分为适配 GitHub Release 单文件上限的分片并生成 manifest.json。"""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "qwen3.5-4b-longyu-q4_k_m.gguf"
OUT_DIR = ROOT / "finetune" / ".cache" / "release_models_v4"
REPO = "wliked69/gpt-translator"
TAG = "models-v4"
# 每片 1.40 GiB（远低于 GitHub Release 2.0 GiB 单文件上限）
CHUNK_BYTES = 1400 * 1024 * 1024


def main():
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL
    if not model_path.is_file():
        raise SystemExit(f"找不到模型文件：{model_path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*"):
        if old.is_file():
            old.unlink()

    total_size = model_path.stat().st_size
    full_hasher = hashlib.sha256()
    parts = []
    part_idx = 1
    buf_size = 4 * 1024 * 1024

    with model_path.open("rb") as src:
        remaining = total_size
        while remaining > 0:
            part_name = f"{model_path.name}.part{part_idx}"
            part_path = OUT_DIR / part_name
            part_hasher = hashlib.sha256()
            to_write = min(CHUNK_BYTES, remaining)
            written = 0
            with part_path.open("wb") as dst:
                while written < to_write:
                    chunk = src.read(min(buf_size, to_write - written))
                    if not chunk:
                        break
                    dst.write(chunk)
                    full_hasher.update(chunk)
                    part_hasher.update(chunk)
                    written += len(chunk)
            remaining -= written
            parts.append({
                "name": part_name,
                "url": f"https://github.com/{REPO}/releases/download/{TAG}/{part_name}",
                "sizeBytes": written,
                "sha256": part_hasher.hexdigest(),
            })
            print(f"part {part_idx}: {part_name} ({written / (1024 * 1024):.1f} MiB) sha256={parts[-1]['sha256'][:16]}...")
            part_idx += 1

    manifest = {
        "repo": REPO,
        "tag": TAG,
        "modelName": model_path.name,
        "totalBytes": total_size,
        "sha256": full_hasher.hexdigest(),
        "parts": parts,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest ready: {manifest_path} (full sha256={manifest['sha256'][:16]}...)")


if __name__ == "__main__":
    main()
