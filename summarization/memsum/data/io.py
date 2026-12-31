"""Dataset file helpers."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load one JSON object per line."""
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
