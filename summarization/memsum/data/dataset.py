"""JSONL ingestion, sliding sentence chunks, vectorization, and batching."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset

TOKEN_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def tokenize(text: str) -> list[str]:
    """Lowercase and tokenize text with a lightweight Unicode-aware tokenizer."""
    return TOKEN_RE.findall(text.lower())


def split_chunks(text: str, sentences_per_chunk: int = 3, stride: int = 2) -> list[str]:
    """Split text into overlapping sentence chunks, with a word fallback."""
    if sentences_per_chunk < 1 or stride < 1:
        raise ValueError("sentences_per_chunk and stride must be positive")
    sentences = [s.strip() for s in SENTENCE_RE.split(text.strip()) if s.strip()]
    if not sentences and text.strip():
        sentences = [text.strip()]
    chunks = [" ".join(sentences[i:i + sentences_per_chunk])
              for i in range(0, len(sentences), stride)]
    return [chunk for chunk in chunks if chunk]


class Vocabulary:
    """Deterministic vocabulary and multi-hot bag-of-words encoder."""
    def __init__(self, tokens: Iterable[str] = (), min_freq: int = 1, max_size: int = 50000) -> None:
        counts = Counter(tokens)
        words = sorted((w for w, c in counts.items() if c >= min_freq), key=lambda w: (-counts[w], w))
        self.stoi = {word: i for i, word in enumerate(words[:max_size])}

    def __len__(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> Tensor:
        """Encode text as a normalized multi-hot float vector."""
        vector = torch.zeros(len(self), dtype=torch.float32)
        ids = {self.stoi[t] for t in tokenize(text) if t in self.stoi}
        if ids:
            vector[list(ids)] = 1.0 / len(ids) ** 0.5
        return vector


@dataclass
class Example:
    """One source document, reference summary, and its candidate memory chunks."""
    source: str
    summary: str
    chunks: list[str]


class SummarizationDataset(Dataset[dict[str, Any]]):
    """Prepare source/summary records for extractive chunk ranking.

    Records use ``article``/``highlights`` (CNN/DailyMail) or ``source``/``summary``.
    The supervised candidate is the source chunk with greatest token overlap with
    the reference summary, a simple oracle extractive target suitable for CE.
    """
    def __init__(self, records: Sequence[dict[str, Any]], vocab: Vocabulary,
                 sentences_per_chunk: int = 3, stride: int = 2,
                 encoder: Callable[[Sequence[str]], Tensor] | None = None) -> None:
        self.vocab = vocab
        self.encoder = encoder
        self.examples: list[Example] = []
        for record in records:
            source = str(record.get("article", record.get("source", ""))).strip()
            summary = str(record.get("highlights", record.get("summary", ""))).strip()
            if not source or not summary:
                continue
            chunks = split_chunks(source, sentences_per_chunk, stride) or [source]
            self.examples.append(Example(source, summary, chunks))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        ex = self.examples[index]
        target = set(tokenize(ex.summary))
        overlaps = [len(target.intersection(tokenize(chunk))) for chunk in ex.chunks]
        best = max(range(len(overlaps)), key=overlaps.__getitem__)
        if self.encoder is None:
            query = self.vocab.encode(ex.source)
            vectors = torch.stack([self.vocab.encode(c) for c in ex.chunks])
        else:
            encoded = self.encoder([ex.source, *ex.chunks])
            query, vectors = encoded[0], encoded[1:]
        return {"query": query,
                "keys": vectors,
                "values": vectors.clone(),
                "target": best, "source": ex.source, "summary": ex.summary,
                "chunks": ex.chunks}


def collate_memories(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable memory stacks and preserve text metadata for evaluation."""
    if not batch:
        raise ValueError("cannot collate an empty batch")
    max_mem = max(item["keys"].shape[0] for item in batch)
    dim = batch[0]["query"].numel()
    bsz = len(batch)
    keys = torch.zeros(bsz, max_mem, dim)
    values = torch.zeros_like(keys)
    mask = torch.zeros(bsz, max_mem, dtype=torch.bool)
    targets = torch.empty(bsz, dtype=torch.long)
    for i, item in enumerate(batch):
        n = item["keys"].shape[0]
        keys[i, :n] = item["keys"]
        values[i, :n] = item["values"]
        mask[i, :n] = True
        targets[i] = item["target"]
    return {"query": torch.stack([x["query"] for x in batch]), "keys": keys,
            "values": values, "mask": mask, "target": targets,
            "source": [x["source"] for x in batch],
            "summary": [x["summary"] for x in batch],
            "chunks": [x["chunks"] for x in batch]}
