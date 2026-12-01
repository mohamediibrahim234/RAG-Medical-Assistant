"""
Embeddings Pipeline - converts every chunk in chunks.json into a vector
using a multilingual model, so we can search by meaning in both Arabic
and English.

Output:
- data/processed/embeddings.npy        -> the vectors (one row per chunk)
- data/processed/embeddings_meta.json  -> chunk_id list, same order as the rows

=== EDIT LOG ===
- [SPEED] Auto-detects a GPU (CUDA / Apple MPS). On a Colab T4 this runs
  roughly 20-40x faster than a laptop CPU; fp16 + a bigger batch is used
  on CUDA. Falls back to CPU transparently.
- [NEW] Paths come from scripts/_paths.py (env-overridable for Colab).
"""

import json

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from _paths import CHUNKS_FILE, EMBEDDINGS_FILE, META_FILE, EMBEDDING_MODEL_NAME  # noqa: E402


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_FILE.name}")

    device = pick_device()
    print(f"Loading '{EMBEDDING_MODEL_NAME}' on {device.upper()} (first run downloads ~1GB)...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
    if device == "cuda":
        model.half()  # fp16: ~2x faster, half the VRAM, same retrieval quality for e5
    batch_size = 256 if device == "cuda" else 32

    # e5 models require a "passage: " prefix on documents (and "query: " on questions)
    texts = [f"passage: {c['text']}" for c in chunks]

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine similarity == dot product
    ).astype(np.float32)

    np.save(EMBEDDINGS_FILE, embeddings)
    meta = [{"chunk_id": c["chunk_id"], "source_file": c["source_file"]} for c in chunks]
    META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSaved {embeddings.shape[0]} vectors of dimension {embeddings.shape[1]}")
    print(f"Embeddings: {EMBEDDINGS_FILE}")
    print(f"Metadata:   {META_FILE}")


if __name__ == "__main__":
    main()
