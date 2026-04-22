#!/usr/bin/env python3
"""Convert AndroidControl bbox JSON array into grounding-style train/val JSONL.

Input item schema (simplified):
{
  "image": "xxx.png",
  "conversations": [
    {"from": "human", "value": "<image> Click on ..."},
    {"from": "gpt", "bbox_gt": [x1, y1, x2, y2], ...}
  ]
}

Output line schema:
{
  "filename": "xxx.png",
  "height": 1920,
  "width": 1080,
  "grounding": {
    "caption": "target phrase",
    "regions": [{"bbox": [x1, y1, x2, y2], "phrase": "target phrase"}]
  }
}
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import random
import re
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert AndroidControl bbox JSON into grounding train/val JSONL."
    )
    parser.add_argument(
        "--src-json",
        required=True,
        help="Path to source JSON array (e.g. androidcontrol_bbox.json).",
    )
    parser.add_argument(
        "--img-root",
        required=True,
        help="Directory containing image files referenced by `image` field.",
    )
    parser.add_argument("--out-train", required=True, help="Output train jsonl path.")
    parser.add_argument("--out-val", required=True, help="Output val jsonl path.")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.02,
        help="Validation split ratio in [0, 1). Default: 0.02.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Parallel workers for image-size probing. Default: 32.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5000,
        help="Print progress every N files while probing sizes. Default: 5000.",
    )
    return parser.parse_args()


def _clean_instruction(text: str) -> str:
    text = (text or "").replace("<image>", " ").strip()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".!? ")
    lower = text.lower()
    prefixes = (
        "click on ",
        "click ",
        "tap on ",
        "tap ",
        "press ",
        "select ",
    )
    for p in prefixes:
        if lower.startswith(p):
            text = text[len(p):].strip()
            break
    return text if text else "target"


def _to_xyxy_abs(norm_bbox: list[float], width: int, height: int) -> list[float] | None:
    if not isinstance(norm_bbox, list) or len(norm_bbox) != 4:
        return None
    x1, y1, x2, y2 = norm_bbox
    try:
        x1 = float(x1) * width
        y1 = float(y1) * height
        x2 = float(x2) * width
        y2 = float(y2) * height
    except Exception:
        return None

    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _extract_pair(conversations: list[dict]) -> tuple[str, list[float] | None]:
    human_text = ""
    bbox = None
    for msg in conversations:
        if not isinstance(msg, dict):
            continue
        role = msg.get("from")
        if role == "human" and not human_text:
            human_text = str(msg.get("value", ""))
        if role == "gpt" and isinstance(msg.get("bbox_gt"), list) and len(msg["bbox_gt"]) == 4:
            bbox = msg["bbox_gt"]
    return human_text, bbox


def _probe_one_size(img_root: Path, filename: str) -> tuple[str, tuple[int, int] | None]:
    img_path = img_root / filename
    if not img_path.is_file():
        return filename, None
    try:
        with Image.open(img_path) as im:
            width, height = im.size
    except Exception:
        return filename, None
    return filename, (int(width), int(height))


def _build_size_map(
    img_root: Path,
    filenames: list[str],
    workers: int,
    progress_every: int,
) -> dict[str, tuple[int, int]]:
    unique_filenames = sorted(set(filenames))
    workers = max(1, int(workers))
    progress_every = max(1, int(progress_every))
    total = len(unique_filenames)
    print(
        f"[INFO] probing image sizes for {total} unique files with {workers} workers",
        flush=True,
    )

    size_map: dict[str, tuple[int, int]] = {}
    probe = partial(_probe_one_size, img_root)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, (filename, size) in enumerate(pool.map(probe, unique_filenames), 1):
            if size is not None:
                size_map[filename] = size
            if idx % progress_every == 0 or idx == total:
                print(f"[INFO] size probe progress: {idx}/{total}", flush=True)
    return size_map


def convert(args: argparse.Namespace) -> dict:
    src_json = Path(args.src_json).expanduser().resolve()
    img_root = Path(args.img_root).expanduser().resolve()
    out_train = Path(args.out_train).expanduser().resolve()
    out_val = Path(args.out_val).expanduser().resolve()

    raw = json.loads(src_json.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise RuntimeError(f"Expected top-level list in {src_json}, got {type(raw)}")

    filenames = []
    for item in raw:
        if isinstance(item, dict):
            name = item.get("image")
            if name:
                filenames.append(str(name))

    size_map = _build_size_map(
        img_root=img_root,
        filenames=filenames,
        workers=args.workers,
        progress_every=args.progress_every,
    )

    converted = []
    missing_image = 0
    bad_bbox = 0
    bad_conv = 0
    for item in raw:
        if not isinstance(item, dict):
            bad_conv += 1
            continue
        filename = item.get("image")
        if not filename:
            bad_conv += 1
            continue
        size = size_map.get(str(filename))
        if size is None:
            missing_image += 1
            continue

        human_text, norm_bbox = _extract_pair(item.get("conversations", []))
        if norm_bbox is None:
            bad_bbox += 1
            continue

        width, height = size

        abs_bbox = _to_xyxy_abs(norm_bbox, width, height)
        if abs_bbox is None:
            bad_bbox += 1
            continue

        phrase = _clean_instruction(human_text)
        out_item = {
            "filename": str(filename),
            "height": int(height),
            "width": int(width),
            "grounding": {
                "caption": phrase,
                "regions": [{"bbox": abs_bbox, "phrase": phrase}],
            },
        }
        converted.append(out_item)

    rnd = random.Random(args.seed)
    rnd.shuffle(converted)

    if not (0.0 <= args.val_ratio < 1.0):
        raise ValueError(f"--val-ratio must be in [0, 1), got {args.val_ratio}")
    val_count = int(len(converted) * args.val_ratio)
    if val_count <= 0 and len(converted) > 1:
        val_count = 1

    val_items = converted[:val_count]
    train_items = converted[val_count:]

    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)

    with out_train.open("w", encoding="utf-8") as f:
        for x in train_items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with out_val.open("w", encoding="utf-8") as f:
        for x in val_items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    stats = {
        "src_json": str(src_json),
        "img_root": str(img_root),
        "total_raw": len(raw),
        "converted": len(converted),
        "train": len(train_items),
        "val": len(val_items),
        "missing_image": missing_image,
        "bad_bbox_or_conv": bad_bbox + bad_conv,
        "out_train": str(out_train),
        "out_val": str(out_val),
    }
    return stats


def main() -> None:
    args = parse_args()
    stats = convert(args)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
