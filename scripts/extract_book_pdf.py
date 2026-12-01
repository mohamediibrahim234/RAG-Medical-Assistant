"""
Extracts text from a book PDF and saves it into data/raw/ in the same
format as the other sources, so process_documents.py picks it up
automatically alongside MedQuAD and Wikipedia.

Usage:
    python scripts/extract_book_pdf.py --pdf path/to/book.pdf \
        --title "Anatomy and Physiology 2e" \
        --license "OpenStax - CC BY 4.0" \
        --attribution "Betts et al., OpenStax, https://openstax.org/details/books/anatomy-and-physiology-2e" \
        --slug book_anatomy_and_physiology_2e

=== EDIT LOG ===
- [FIX #22] The header used to hardcode "SOURCE: OpenStax ..." while the
  book was actually the Gale Encyclopedia of Medicine. The header is now
  always built from --title / --license / --attribution so they stay in sync.
- [NEW] Everything is a CLI flag (or PDF_PATH env var) - no more editing
  the file to switch books, and it works unchanged on Colab.

>>> LICENSING: only ingest books whose license allows redistribution of
    derived text (e.g. OpenStax CC BY). The Gale Encyclopedia is
    copyrighted - don't ship it in a public deployment.
"""

import argparse
import re
from pathlib import Path

import pdfplumber

from _paths import RAW_DIR, PDF_PATH  # noqa: E402


def extract_text(pdf_path: Path) -> str:
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        for i, page in enumerate(pdf.pages, start=1):
            pages_text.append(page.extract_text() or "")
            if i % 100 == 0:
                print(f"  ...processed {i}/{total} pages")
    return "\n".join(pages_text)


def clean_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pdf", type=Path, default=PDF_PATH)
    p.add_argument("--title", default="Anatomy and Physiology 2e")
    p.add_argument("--license", default="OpenStax - Creative Commons Attribution 4.0 (CC BY 4.0)")
    p.add_argument("--attribution", default="Betts, J. G. et al. Anatomy and Physiology 2e. OpenStax. https://openstax.org/details/books/anatomy-and-physiology-2e")
    p.add_argument("--slug", default=None, help="output file name (without .txt); defaults to book_<title>")
    args = p.parse_args()

    if not args.pdf.exists():
        raise SystemExit(f"ERROR: PDF not found at {args.pdf} (pass --pdf or set PDF_PATH)")

    slug = args.slug or "book_" + re.sub(r"[^a-z0-9]+", "_", args.title.lower()).strip("_")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Extracting text from: {args.pdf.name}")
    cleaned = clean_text(extract_text(args.pdf))

    header = (
        f"SOURCE: {args.license}\n"
        f"TOPIC: {args.title}\n"
        f"ATTRIBUTION: {args.attribution}\n\n"
    )
    out_path = RAW_DIR / f"{slug}.txt"
    out_path.write_text(header + cleaned, encoding="utf-8")

    print(f"\nSaved: {out_path}")
    print(f"Word count: {len(cleaned.split()):,}")


if __name__ == "__main__":
    main()
