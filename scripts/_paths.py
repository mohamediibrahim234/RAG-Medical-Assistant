"""
Shared paths for every offline pipeline script.

Defaults point inside the repo (./data, ./MedQuAD), but every path can be
overridden with an environment variable - that's how the Colab notebook
points the scripts at Google Drive without editing any code:

    DATA_DIR      -> folder that holds raw/ and processed/   (default: <repo>/data)
    MEDQUAD_DIR   -> clone of https://github.com/abachaa/MedQuAD (default: <repo>/MedQuAD)
    PDF_PATH      -> book PDF for extract_book_pdf.py        (default: <repo>/book.pdf)
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Let scripts import repo-level modules (search.py, reranker.py, ...)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Windows consoles default to cp1252 and crash on Arabic output.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MEDQUAD_DIR = Path(os.environ.get("MEDQUAD_DIR", REPO_ROOT / "MedQuAD"))
PDF_PATH = Path(os.environ.get("PDF_PATH", REPO_ROOT / "book.pdf"))

CHUNKS_FILE = PROCESSED_DIR / "chunks.json"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
META_FILE = PROCESSED_DIR / "embeddings_meta.json"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-base"
