#!/usr/bin/env python
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "datasets>=2.0",
# ]
# ///
"""Hydrate the SearchQA split for SkillOpt.

The repo ships only an ID manifest (``data/searchqa_id_split/``).
This script downloads the ``lucadiliello/searchqa`` dataset from Hugging
Face, indexes it by the ``key`` field, then writes the full runnable
examples into the ``split_dir`` layout SkillOpt expects:

    data/searchqa_split/
    ├── train/items.json
    ├── val/items.json
    └── test/items.json

The partition (which id goes to train/val/test) is taken verbatim from the ID
manifest, so the split matches the paper's split exactly.

Usage:
    uv run scripts/hydrate_searchqa.py
    uv run scripts/hydrate_searchqa.py --out data/searchqa_split
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ID_MANIFEST_DIR = "data/searchqa_id_split"
HF_REPO = "lucadiliello/searchqa"
HF_SPLITS = ("train", "validation")
SPLITS = ("train", "val", "test")


def _read_manifest() -> dict:
    with open(os.path.join(ID_MANIFEST_DIR, "split_manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def _build_index() -> dict[str, dict]:
    from datasets import load_dataset

    print(f"Loading {HF_REPO} from Hugging Face (train + validation)...")
    index: dict[str, dict] = {}
    for hf_split in HF_SPLITS:
        ds = load_dataset(HF_REPO, split=hf_split)
        for row in ds:
            index[row["key"]] = {
                "id": row["key"],
                "question": row["question"],
                "context": row["context"],
                "answers": row["answers"],
            }
        print(f"  {hf_split}: {len(ds)} rows indexed")
    print(f"  total: {len(index)} unique items")
    return index


def _manifest_ids(split: str) -> list[str]:
    with open(os.path.join(ID_MANIFEST_DIR, split, "items.json"), encoding="utf-8") as f:
        return [row["id"] for row in json.load(f)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        default="data/searchqa_split",
        help="Destination split_dir (default: data/searchqa_split)",
    )
    args = ap.parse_args()

    manifest = _read_manifest()
    print(f"Manifest: {manifest['benchmark']} — {manifest['counts']}")

    index = _build_index()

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
