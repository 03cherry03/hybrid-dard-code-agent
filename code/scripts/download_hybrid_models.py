#!/usr/bin/env python3
"""Prepare the exact frozen Qwen AR and DiffuCoder cpGRPO models used by HybridDARD.

Separate from the old baseline prepare step, which downloads DiffuCoder-Instruct.
This command never runs by default; use --download explicitly on a login node.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

MODELS = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
    "apple/DiffuCoder-7B-cpGRPO": "98bc42bfd871eeec92fd0a8439ab34f75b405204",
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args(argv)
    root = args.data_root.expanduser().resolve()
    print(json.dumps({"models": MODELS, "root": str(root), "download": args.download}, indent=2))
    if not args.download:
        return 0
    from huggingface_hub import snapshot_download
    cache = root / "cache/huggingface/hub"
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for model, revision in MODELS.items():
        path = Path(snapshot_download(
            repo_id=model, revision=revision, cache_dir=cache,
            allow_patterns=["*.safetensors", "*.json", "*.py", "*.txt", "*.model",
                            "*.tiktoken", "LICENSE*", "README.md"], max_workers=2,
        ))
        if path.name != revision:
            raise ValueError(f"Resolved revision differs from pin for {model}")
        paths[model] = str(path)
    output = root / "models" / "hybrid_model_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"pinned_models": MODELS, "snapshots": paths}, indent=2) + "\n")
    print("Prepared pinned models for offline HybridDARD evaluation:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
