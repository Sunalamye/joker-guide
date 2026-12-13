#!/usr/bin/env python3
"""Recover the v0.6 SiLU 2x256 inference policy from verified Hub fragments.

No pickle is loaded. Requires huggingface_hub and safetensors (with torch).
The default revision pins the exact verified recovery snapshot.
"""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

REPO = "Soane/joker-guide-checkpoints"
REVISION = "672eaeaf46e32f3e9a23775aa3358fca34d75828"
MANIFEST = "recovery/v060_silu_2x256_1B/manifest.json"


def require_match(data, size, digest, label):
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Size/SHA-256 mismatch: {label}")


def recover(output, revision=REVISION, force=False):
    output = Path(output)
    if output.exists() and not force:
        raise FileExistsError(f"{output} exists; use --force to replace")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(hf_hub_download(REPO, MANIFEST, revision=revision)).read_text())
    if manifest["format"] != "jg-recovery-sharded-safetensors-v1":
        raise ValueError("Unsupported recovery format")
    state = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        for i, (name, entry) in enumerate(manifest["files"].items()):
            chunks = []
            for part in entry["parts"]:
                data = Path(hf_hub_download(REPO, part["path"], revision=revision)).read_bytes()
                require_match(data, part["size"], part["sha256"], part["path"])
                chunks.append(data)
            raw = b"".join(chunks)
            require_match(raw, entry["size"], entry["sha256"], name)
            shard = root / f"shard-{i}.safetensors"
            shard.write_bytes(raw)
            tensors = load_file(str(shard))
            if set(state) & set(tensors):
                raise ValueError("Duplicate tensor name")
            if any(manifest["weight_map"].get(k) != name for k in tensors):
                raise ValueError("Tensor-to-shard map mismatch")
            state.update(tensors)
        if set(state) != set(manifest["weight_map"]) or len(state) != manifest["tensor_count"]:
            raise ValueError("Incomplete tensor set")
        assembled = root / "model.safetensors"
        save_file(state, str(assembled), metadata=manifest["original_metadata"])
        os.replace(assembled, output)
    print(f"Recovered {len(state)} tensors / {sum(v.numel() for v in state.values()):,} parameters")
    print(f"{output} SHA-256: {hashlib.sha256(output.read_bytes()).hexdigest()}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("model.safetensors"))
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    recover(args.output, args.revision, args.force)
