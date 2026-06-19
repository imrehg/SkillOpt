#!/usr/bin/env python
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "huggingface-hub>=0.20",
# ]
# ///
"""Hydrate the LiveMathematicianBench split for SkillOpt.

The repo ships only an ID manifest (``data/livemathematicianbench_id_split/``).
This script downloads the official raw ``qa_*_final.json`` files from Hugging
Face, normalizes them with the repo's own dataloader, then writes the full
runnable examples into the ``split_dir`` layout SkillOpt expects:

    data/livemathematicianbench_split/
    ├── train/items.json
    ├── val/items.json
    └── test/items.json

The partition (which id goes to train/val/test) is taken verbatim from the ID
manifest, so the split matches the paper's 2:1:7 / seed-42 split exactly.

Usage:
    python scripts/hydrate_livemath.py
    python scripts/hydrate_livemath.py --out data/livemathematicianbench_split
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Make ``import skillopt`` work when run from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skillopt.envs.livemathematicianbench.dataloader import load_items  # noqa: E402

REPO_ID = "LiveMathematicianBench/LiveMathematicianBench"
ID_MANIFEST_DIR = "data/livemathematicianbench_id_split"
SPLITS = ("train", "val", "test")


def _read_manifest_revision() -> str:
    with open(os.path.join(ID_MANIFEST_DIR, "split_manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    return manifest["source_revision"], manifest["source_files"]


def _download_sources(revision: str, source_files: list[str]) -> list[str]:
    from huggingface_hub import hf_hub_download

    local_paths = []
    for rel in source_files:
        path = hf_hub_download(REPO_ID, rel, repo_type="dataset", revision=revision)
        local_paths.append(path)
        print(f"  downloaded {rel}")
    return local_paths


def _build_normalized_index(local_paths: list[str]) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for path in local_paths:
        for item in load_items(path):  # repo's own normalizer; keys items by <month>:<no>
            index[item["id"]] = item
    return index


def _manifest_ids(split: str) -> list[str]:
    with open(os.path.join(ID_MANIFEST_DIR, split, "items.json"), encoding="utf-8") as f:
        return [row["id"] for row in json.load(f)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/livemathematicianbench_split",
                    help="Destination split_dir (default: data/livemathematicianbench_split)")
    args = ap.parse_args()

    revision, source_files = _read_manifest_revision()
    print(f"Source revision: {revision}")
    print("Downloading raw qa_*_final.json files from Hugging Face...")
    local_paths = _download_sources(revision, source_files)

    print("Normalizing with the repo dataloader...")
    index = _build_normalized_index(local_paths)
    print(f"  {len(index)} normalized items available")

    total_written = 0
    missing: list[str] = []
    for split in SPLITS:
        ids = _manifest_ids(split)
        items = []
        for item_id in ids:
            hit = index.get(item_id)
            if hit is None:
                missing.append(item_id)
                continue
            items.append(hit)
        split_dir = os.path.join(args.out, split)
        os.makedirs(split_dir, exist_ok=True)
        out_path = os.path.join(split_dir, "items.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
        print(f"  {split:5s}: wrote {len(items)}/{len(ids)} items → {out_path}")
        total_written += len(items)

    if missing:
        print(f"\nWARNING: {len(missing)} manifest id(s) not found in the raw data:")
        print("  " + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
        sys.exit(1)

    print(f"\nDone. {total_written} items written under {args.out}")


if __name__ == "__main__":
    main()
