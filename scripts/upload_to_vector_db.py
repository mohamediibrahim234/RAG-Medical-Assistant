"""
Uploads chunks.json + embeddings.npy + embeddings_meta.json into Qdrant
Cloud, so the Streamlit app never has to hold the vectors in RAM.

Setup:
1. Create a free cluster at https://cloud.qdrant.io
2. Put QDRANT_URL / QDRANT_API_KEY / QDRANT_COLLECTION in .env
   (or Colab Secrets - the notebook loads them for you)
3. python scripts/upload_to_vector_db.py

=== EDIT LOG ===
- [FIX] `recreate_collection()` is deprecated/removed in recent
  qdrant-client versions -> now delete_collection + create_collection.
- [SPEED] Uses upload_points() with parallel workers + retries instead of
  a manual one-batch-at-a-time upsert loop.
- [NEW] Payload index on `topic` so filtered queries stay fast.
"""

import json
import os

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PayloadSchemaType, PointStruct, VectorParams

from _paths import CHUNKS_FILE, EMBEDDINGS_FILE, META_FILE  # noqa: E402  (also loads .env)

QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")  # optional for local docker
COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION", "medical_chunks")
UPLOAD_BATCH_SIZE = 256


def main():
    if not QDRANT_URL:
        raise SystemExit("QDRANT_URL is not set (see .env.example).")

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    embeddings = np.load(EMBEDDINGS_FILE)
    if embeddings.shape[0] != len(meta):
        raise SystemExit("embeddings.npy and embeddings_meta.json are out of sync - rerun generate_embeddings.py")

    chunk_lookup = {c["chunk_id"]: c for c in chunks}
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)

    print(f"(Re)creating collection '{COLLECTION_NAME}' (dim={embeddings.shape[1]}, cosine)...")
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE),
    )
    client.create_payload_index(COLLECTION_NAME, field_name="topic", field_schema=PayloadSchemaType.KEYWORD)

    seen_texts = set()
    skipped = [0]

    def points():
        for i, m in enumerate(meta):
            chunk = chunk_lookup[m["chunk_id"]]
            # Skip exact-duplicate chunks (e.g. the same book saved under two
            # file names) so they can't crowd the top-k with copies.
            if chunk["text"] in seen_texts:
                skipped[0] += 1
                continue
            seen_texts.add(chunk["text"])
            yield PointStruct(
                id=m["chunk_id"],
                vector=embeddings[i].tolist(),
                payload={
                    "text": chunk["text"],
                    "topic": chunk.get("topic"),
                    "source_file": chunk.get("source_file"),
                    "chunk_index_in_doc": chunk.get("chunk_index_in_doc"),
                },
            )

    print(f"Uploading {len(meta)} points...")
    client.upload_points(
        collection_name=COLLECTION_NAME,
        points=points(),
        batch_size=UPLOAD_BATCH_SIZE,
        parallel=1,  # generator closure state (dedup) must stay in one process
        max_retries=3,
        wait=True,
    )

    count = client.count(collection_name=COLLECTION_NAME).count
    print(f"\nDone. Collection '{COLLECTION_NAME}' now has {count} points "
          f"({skipped[0]} duplicate chunks skipped).")


if __name__ == "__main__":
    main()
