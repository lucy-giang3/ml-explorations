"""Generate a ranked extractive summary from raw text."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from memsum.data.dataset import Vocabulary, split_chunks
from memsum.data.dense import SentenceTransformerEncoder
from memsum.models import MultiHopKVMemNet

def summarize(text: str, checkpoint: str | Path, top_k: int = 1) -> list[str]:
    """Return the highest-ranked source chunks from a raw document."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocab = Vocabulary(); vocab.stoi = ckpt["vocab"]
    chunks = split_chunks(text, ckpt["chunk_sentences"], ckpt["stride"]) or [text]
    if ckpt.get("dense_model"):
        encoder = SentenceTransformerEncoder(ckpt["dense_model"])
        encoded = encoder([text, *chunks]); query, vectors = encoded[:1], encoded[1:]
    else:
        query = vocab.encode(text).unsqueeze(0)
        vectors = torch.stack([vocab.encode(chunk) for chunk in chunks]).unsqueeze(0)
    model = MultiHopKVMemNet(ckpt["input_dim"], num_hops=ckpt["hops"])
    model.load_state_dict(ckpt["model"]); model.eval()
    with torch.no_grad(): scores, _ = model(query, vectors, vectors)
    indices = scores[0].topk(min(max(top_k, 1), len(chunks))).indices.tolist()
    return [chunks[i] for i in indices]

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True); p.add_argument("--text", help="Raw text")
    p.add_argument("--input", help="UTF-8 file containing raw text"); p.add_argument("--top-k", type=int, default=1)
    a = p.parse_args()
    text = a.text if a.text is not None else Path(a.input).read_text(encoding="utf-8") if a.input else ""
    if not text.strip(): p.error("provide --text or --input with nonempty text")
    print("\n".join(summarize(text, a.checkpoint, a.top_k)))

if __name__ == "__main__": main()
