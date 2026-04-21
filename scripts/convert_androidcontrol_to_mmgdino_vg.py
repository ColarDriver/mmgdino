#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def _find_all_spans(text: str, sub: str):
    spans = []
    if not sub:
        return spans
    start = 0
    while True:
        idx = text.find(sub, start)
        if idx < 0:
            break
        spans.append([idx, idx + len(sub)])
        start = idx + len(sub)
    return spans


def _resolve_tokens_positive(caption: str, phrase: str):
    caption = caption or ""
    phrase = phrase or ""

    # 1) exact match search
    spans = _find_all_spans(caption, phrase)
    if spans:
        return spans

    # 2) case-insensitive fallback
    lower_caption = caption.lower()
    lower_phrase = phrase.lower()
    spans = _find_all_spans(lower_caption, lower_phrase)
    if spans:
        return spans

    # 3) safest fallback: use full caption span (keeps sample trainable)
    if caption:
        return [[0, len(caption)]]
    return [[0, 0]]


def convert_file(src_jsonl: Path, dst_jsonl: Path):
    total = 0
    existing = 0
    generated = 0
    fallback_full_caption = 0

    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with src_jsonl.open("r", encoding="utf-8") as fin, dst_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            total += 1

            grounding = item.get("grounding")
            if isinstance(grounding, dict):
                caption = grounding.get("caption", "")
                regions = grounding.get("regions", [])
                if isinstance(regions, list):
                    for region in regions:
                        if not isinstance(region, dict):
                            continue
                        tokens = region.get("tokens_positive")
                        if isinstance(tokens, list) and len(tokens) > 0:
                            existing += 1
                            continue
                        phrase = region.get("phrase", "")
                        spans = _resolve_tokens_positive(caption, phrase)
                        if spans == [[0, len(caption)]] and phrase and phrase not in caption and phrase.lower() not in caption.lower():
                            fallback_full_caption += 1
                        region["tokens_positive"] = spans
                        generated += 1

            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "src": str(src_jsonl),
                "dst": str(dst_jsonl),
                "total_items": total,
                "existing_tokens_positive": existing,
                "generated_tokens_positive": generated,
                "fallback_full_caption": fallback_full_caption,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert AndroidControl/Open-GroundingDino VG jsonl to MM-GDINO ODVG-compatible jsonl by adding tokens_positive."
    )
    parser.add_argument("--src", required=True, help="Source jsonl path")
    parser.add_argument("--dst", required=True, help="Destination jsonl path")
    return parser.parse_args()


def main():
    args = parse_args()
    convert_file(Path(args.src), Path(args.dst))


if __name__ == "__main__":
    main()

