"""
Real Data Extraction - builds data/raw/*.txt files from the real MedQuAD dataset
(47,457 QA pairs from 12 NIH websites, CC BY 4.0 license).

=== EDIT LOG (see CHANGELOG.md for details) ===
- [FIX #21] Deduplication key changed from `answer[:200]` to a normalized
  full-answer hash, so two answers that only differ in whitespace / casing
  in their *first* 200 chars but are otherwise duplicates (or two answers
  that are identical after the first 200 chars) are handled correctly.
"""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
import re

from _paths import RAW_DIR, MEDQUAD_DIR  # noqa: E402  (env-overridable, see _paths.py)
SKIP_SOURCE_DIRS = {"10_MPlus_ADAM_QA", "11_MPlusDrugs_QA", "12_MPlusHerbsSupplements_QA"}

TARGET_DISEASES = {
    # chronic / serious diseases
    "diabetes": "diabetes",
    "hypertension": "high blood pressure",
    "asthma": "asthma",
    "copd": "copd",
    "coronary_heart_disease": "coronary heart disease",
    "stroke": "stroke",
    "obesity": "overweight and obesity",
    "depression": "depression",
    "anxiety_disorders": "anxiety disorders",
    "rheumatoid_arthritis": "rheumatoid arthritis",
    "osteoarthritis": "osteoarthritis",
    "migraine": "migraine",
    "epilepsy": "epilepsy",
    "alzheimers_disease": "alzheimer's disease",
    "parkinsons_disease": "parkinson's disease",
    "kidney_disease": "kidney disease",
    "anemia": "anemia",
    "hepatitis_b": "what i need to know about hepatitis b",
    "hepatitis_c": "what i need to know about hepatitis c",
    "pneumonia": "pneumonia",
    "tuberculosis": "tuberculosis (tb)",
    "hiv_aids": "hiv/aids",
    "psoriasis": "psoriasis",
    "eczema": "eczema",
    "osteoporosis": "osteoporosis",
    "hypothyroidism": "hypothyroidism",
    "hyperthyroidism": "hyperthyroidism",
    "gerd": "gerd",
    "peptic_ulcer": "peptic ulcer",
    "irritable_bowel_syndrome": "irritable bowel syndrome",
    "celiac_disease": "celiac disease",
    "crohns_disease": "crohn's disease",
    "ulcerative_colitis": "ulcerative colitis",
    "gallstones": "gallstones",
    "kidney_stones": "kidney stones in adults",
    "urinary_tract_infection": "urinary tract infections",
    "prostate_cancer": "prostate cancer",
    "breast_cancer": "breast cancer",
    "lung_cancer": "lung cancer",
    "colon_cancer": "colon cancer",
    "melanoma": "melanoma",
    "multiple_sclerosis": "multiple sclerosis",
    "lupus": "lupus",
    "fibromyalgia": "fibromyalgia",
    "sleep_apnea": "sleep apnea",
    "insomnia": "insomnia",
    "sinusitis": "sinusitis",
    "gout": "gout",
    # common everyday illnesses
    "common_cold": "common cold",
    "flu": "flu",
    "fever": "fever",
    "gastroenteritis": "gastroenteritis",
    "hay_fever": "hay fever",
    "food_allergy": "food allergy",
    "allergy": "allergy",
    "chickenpox": "chickenpox",
    "measles": "measles",
    "mumps": "mumps",
    "rubella": "rubella",
    "sore_throat": "sore throat",
    "ear_infections": "ear infections",
    "diarrhea": "diarrhea",
    "constipation": "constipation",
    "headache": "headache",
    "cough": "cough",
    "acute_bronchitis": "acute bronchitis",
}


def build_focus_index() -> dict:
    index = {}
    for xml_file in MEDQUAD_DIR.glob("*/*.xml"):
        if xml_file.parent.name in SKIP_SOURCE_DIRS:
            continue
        try:
            root = ET.parse(xml_file).getroot()
        except ET.ParseError:
            continue
        focus = root.findtext("Focus")
        if focus:
            index.setdefault(focus.strip().lower(), []).append(xml_file)
    return index


def extract_qa_pairs(xml_file: Path):
    root = ET.parse(xml_file).getroot()
    url = root.attrib.get("url", "")
    source = root.attrib.get("source", "")
    pairs = []
    for qa in root.iter("QAPair"):
        q = qa.findtext("Question")
        a = qa.findtext("Answer")
        if q and a and a.strip():
            pairs.append((q.strip(), a.strip()))
    return pairs, url, source


def clean_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def _dedup_key(answer: str) -> str:
    """[FIX #21] Normalize the whole answer (collapse whitespace, lowercase)
    and hash it, instead of slicing the first 200 raw characters. This
    catches near-identical answers regardless of where in the text the
    difference used to fall, and is cheap even for long answers."""
    normalized = re.sub(r"\s+", " ", answer).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_document(disease_name: str, xml_files: list) -> str:
    seen_answers = set()
    sections = []
    sources_seen = []

    for xml_file in xml_files:
        pairs, url, source = extract_qa_pairs(xml_file)
        if url and (url, source) not in sources_seen:
            sources_seen.append((url, source))
        for question, answer in pairs:
            key = _dedup_key(answer)
            if key in seen_answers:
                continue
            seen_answers.add(key)
            sections.append(f"Q: {question}\n{answer}")

    header_lines = [
        "SOURCE: MedQuAD dataset (NIH) - Creative Commons Attribution 4.0 (CC BY 4.0)",
        f"TOPIC: {disease_name}",
    ]
    for url, source in sources_seen:
        header_lines.append(f"ORIGINAL SOURCE: {source} - {url}")
    header = "\n".join(header_lines)
    body = "\n\n".join(sections)
    return clean_whitespace(header + "\n\n" + body)


def main():
    if not MEDQUAD_DIR.exists():
        raise SystemExit(
            f"MedQuAD not found at {MEDQUAD_DIR}.\n"
            "Clone it first:  git clone https://github.com/abachaa/MedQuAD.git\n"
            "or set MEDQUAD_DIR to where it lives."
        )
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    focus_index = build_focus_index()

    found, missing = [], []
    for slug, focus_key in TARGET_DISEASES.items():
        xml_files = focus_index.get(focus_key)
        if not xml_files:
            missing.append(focus_key)
            continue
        doc_text = build_document(focus_key.title(), xml_files)
        (RAW_DIR / f"{slug}.txt").write_text(doc_text, encoding="utf-8")
        found.append((slug, len(doc_text.split())))

    print(f"Built {len(found)} disease documents in {RAW_DIR}")
    if missing:
        print(f"Not found ({len(missing)}): {missing}")
    print(f"Total words: {sum(w for _, w in found):,}")


if __name__ == "__main__":
    main()
