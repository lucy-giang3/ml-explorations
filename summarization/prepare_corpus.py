"""Stream a public summarization corpus into MemSum JSONL splits.

Example:
    python prepare_corpus.py --output data/cnn_dailymail --max-train 5000
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

SPACE_RE = re.compile(r"\s+")

def clean_text(text: str) -> str:
    """Normalize whitespace and common serialized sentence boundary tokens."""
    text = text.replace("<s>", " ").replace("</s>", " ").replace("<\n>", " ")
    return SPACE_RE.sub(" ", text).strip()

def write_split(rows: Iterable[dict[str, Any]], path: Path, limit: int) -> dict[str, int]:
    """Write at most limit usable examples and return basic corpus statistics."""
    count = skipped = source_words = summary_words = 0
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            source = clean_text(str(row.get("article", row.get("document", ""))))
            summary = clean_text(str(row.get("highlights", row.get("summary", ""))))
            if len(source.split()) < 30 or len(summary.split()) < 5:
                skipped += 1
                continue
            record = {"article": source, "highlights": summary}
            if row.get("id") is not None:
                record["id"] = str(row["id"])
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            source_words += len(source.split())
            summary_words += len(summary.split())
            if count >= limit:
                break
    return {"examples": count, "skipped_short_or_empty": skipped,
            "mean_article_words": round(source_words / max(count, 1), 1),
            "mean_summary_words": round(summary_words / max(count, 1), 1)}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="abisee/cnn_dailymail",
                        help="Hugging Face dataset repository (default: CNN/DailyMail)")
    parser.add_argument("--config", default="3.0.0", help="Dataset configuration/version")
    parser.add_argument("--output", type=Path, default=Path("data/cnn_dailymail"))
    parser.add_argument("--max-train", type=int, default=5000)
    parser.add_argument("--max-valid", type=int, default=500)
    parser.add_argument("--max-test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    args = parser.parse_args()
    if min(args.max_train, args.max_valid, args.max_test, args.shuffle_buffer) < 1:
        parser.error("split limits and shuffle buffer must be positive")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install corpus preparation dependency: pip install datasets") from exc

    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "dataset": args.dataset, "config": args.config,
        "seed": args.seed, "shuffle_buffer": args.shuffle_buffer,
        "limits": {"train": args.max_train, "validation": args.max_valid, "test": args.max_test},
        "splits": {},
    }
    for split_index, (name, limit) in enumerate((("train", args.max_train), ("validation", args.max_valid), ("test", args.max_test))):
        stream = load_dataset(args.dataset, args.config, split=name, streaming=True)
        stream = stream.shuffle(seed=args.seed + split_index, buffer_size=args.shuffle_buffer)
        destination = args.output / f"{name}.jsonl"
        manifest["splits"][name] = write_split(stream, destination, limit)
        print(f"{name}: {manifest['splits'][name]['examples']} examples -> {destination}")
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote corpus manifest: {manifest_path}")

if __name__ == "__main__":
    main()
