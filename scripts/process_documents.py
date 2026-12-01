"""
Document Processing Pipeline - reads all raw documents, tags each chunk
with its topic/disease name, and splits into overlapping chunks WITHOUT
cutting sentences in half. Output: data/processed/chunks.json

=== EDIT LOG ===
- [NEW] Byte-identical raw files are skipped (content hash). Two copies
  of the same book under different names used to be chunked twice,
  doubling its weight in retrieval and filling the top-k with duplicates.
- [NEW] Paths come from scripts/_paths.py (env-overridable for Colab).
"""
import hashlib
import json
import re

import pysbd

from _paths import RAW_DIR, PROCESSED_DIR, CHUNKS_FILE  # noqa: E402

CHUNK_SIZE_WORDS = 400
CHUNK_OVERLAP_WORDS = 60

_segmenter = pysbd.Segmenter(language="en", clean=False)


def parse_raw_document(raw_text: str):
    """Splits a raw file into (metadata, body) by reading the 'KEY: value'
    header lines at the top until the first blank line."""
    lines = raw_text.split("\n")
    metadata = {}
    body_start = 0
    for i, line in enumerate(lines[:6]):
        match = re.match(r"^([A-Z][A-Z_ ]*):\s*(.*)$", line)
        if match:
            metadata[match.group(1).strip()] = match.group(2).strip()
            body_start = i + 1
        elif line.strip() == "":
            body_start = i + 1
            break
        else:
            break
    body = "\n".join(lines[body_start:]).strip()
    return metadata, body


def clean_text(text: str) -> str:
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_by_sentence(text: str, chunk_size: int, overlap: int):
    sentences = _segmenter.segment(text)
    chunks = []
    current, current_words = [], 0

    for sentence in sentences:
        s_words = len(sentence.split())
        if current and current_words + s_words > chunk_size:
            chunks.append(" ".join(current))
            carried, carried_words = [], 0
            for s in reversed(current):
                w = len(s.split())
                if carried_words + w > overlap:
                    break
                carried.insert(0, s)
                carried_words += w
            current, current_words = carried, carried_words
        current.append(sentence)
        current_words += s_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks, chunk_id = [], 1
    seen_hashes = {}

    files = sorted(RAW_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files in {RAW_DIR} - run the build_dataset_* scripts first.")

    for file_path in files:
        if "list_of" in file_path.name.lower():
            continue

        raw_text = file_path.read_text(encoding="utf-8")
        digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            print(f"  skip duplicate: {file_path.name} (same content as {seen_hashes[digest]})")
            continue
        seen_hashes[digest] = file_path.name

        metadata, body = parse_raw_document(raw_text)
        topic = metadata.get("TOPIC", file_path.stem.replace("_", " ").title())

        cleaned_body = clean_text(body)
        for i, chunk in enumerate(chunk_by_sentence(cleaned_body, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)):
            tagged_text = f"[Topic: {topic}] {chunk}"
            all_chunks.append({
                "chunk_id": chunk_id,
                "source_file": file_path.name,
                "topic": topic,
                "chunk_index_in_doc": i,
                "word_count": len(tagged_text.split()),
                "text": tagged_text,
            })
            chunk_id += 1

    CHUNKS_FILE.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Processed {len(set(c['source_file'] for c in all_chunks))} document(s)")
    print(f"Created {len(all_chunks)} chunks")
    print(f"Saved to: {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
