#!/usr/bin/env python3
"""Reconstruct the verified v0.6 1B training checkpoint without executing pickle."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "Soane/joker-guide-checkpoints"
REVISION = "b0248b60c9452c78ca9671b967773c12cf5e6a18"
MANIFEST = "recovery/v060_silu_2x256_1B/checkpoint/manifest.json"
EXPECTED = "79793fa96ab1c74d26804e0a1d02a8e9db362ae7c57b9d6661c097f5991158ed"


def recover(output, force=False):
    output = Path(output)
    if output.exists() and not force:
        raise FileExistsError(f"{output} exists; use --force to replace")
    output.parent.mkdir(parents=True, exist_ok=True)
    m = json.loads(Path(hf_hub_download(REPO, MANIFEST, revision=REVISION)).read_text())
    if m["status"] != "verified" or m["sha256"] != EXPECTED:
        raise ValueError("Checkpoint manifest not verified or unexpected digest")
    digest = hashlib.sha256()
    size = 0
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        assembled = Path(tmp) / "checkpoint.pt"
        with assembled.open("wb") as out:
            for part in m["chunks"]:
                raw = Path(hf_hub_download(REPO, part["path"], revision=REVISION)).read_bytes()
                if len(raw) != part["size"] or hashlib.sha256(raw).hexdigest() != part["sha256"]:
                    raise ValueError(f"Size/SHA-256 mismatch: {part['path']}")
                out.write(raw)
                digest.update(raw)
                size += len(raw)
        if size != m["size"] or digest.hexdigest() != EXPECTED:
            raise ValueError("Reconstructed checkpoint SHA-256 mismatch")
        os.replace(assembled, output)
    print(f"Verified {output}: {size:,} bytes; SHA-256 {digest.hexdigest()}")
    print("This is a PyTorch pickle checkpoint; load only if you trust its provenance.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("ckpt_1000013824.pt"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    recover(args.output, args.force)
