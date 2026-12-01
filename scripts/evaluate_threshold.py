"""
[NEW FILE] Auto-calibrates RETRIEVAL_CONFIDENCE_THRESHOLD on YOUR real
data, using weak labels derived from the `topic` field that's already
attached to every chunk - so you don't have to hand-label a question set.

=== WHY THIS EXISTS ===
guardrails/confidence.py used to ship with a placeholder threshold
(0.35) with a comment saying "calibrate this before production". This
script IS that calibration step, automated. Run it (locally or on
Colab) once your Qdrant collection is populated.

=== METHOD ===
1. POSITIVE queries: auto-generated from every topic actually present
   in chunks.json (e.g. topic="Diabetes" -> "What are the symptoms of
   diabetes?" + an Arabic equivalent). Ground truth: should_answer=True,
   because a chunk about that exact topic is guaranteed to exist.
2. NEGATIVE queries: a fixed list of clearly off-domain questions
   (see NEGATIVE_QUERIES) that no medical chunk should satisfy. Ground
   truth: should_answer=False.
3. For every query: run the real retrieve() + rerank() from your
   pipeline, record the top raw score AND the top rerank_score.
4. Sweep candidate thresholds, compute precision/recall/F1 for both
   score fields, print the table, and print the recommended value
   (best F1) for each.

Run:
    python scripts/evaluate_threshold.py
"""
import itertools
import random

from sentence_transformers import SentenceTransformer

from _paths import EMBEDDING_MODEL_NAME  # noqa: E402  (also puts the repo root on sys.path + loads .env)
from search import load_data, search  # noqa: E402
from reranker import Reranker  # noqa: E402

RETRIEVAL_TOP_K = 20
FINAL_TOP_K = 5
MAX_TOPICS_TO_SAMPLE = 40  # cap eval size/cost; raise for a more thorough run

POSITIVE_TEMPLATES = [
    "What are the symptoms of {topic}?",
    "How is {topic} treated?",
    "What causes {topic}?",
    "ما هي أعراض {topic}؟",
    "ما هو علاج {topic}؟",
]

# Deliberately off-domain - no chunk in a medical corpus should satisfy these.
NEGATIVE_QUERIES = [
    "What is the best smartphone to buy this year?",
    "How do airplanes stay in the air?",
    "What is the capital of Japan?",
    "How do I bake a chocolate cake?",
    "Who won the last football World Cup?",
    "How does a car engine work?",
    "What is the history of the pyramids of Giza?",
    "How do solar panels generate electricity?",
    "إزاي أتعلم لغة برمجة جديدة؟",
    "ايه أفضل موبايل في السوق دلوقتي؟",
    "إزاي أعمل كيكة شوكولاتة؟",
    "مين كسب كأس العالم الأخير؟",
]


def build_eval_queries(chunk_lookup_topics):
    topics = sorted(set(t for t in chunk_lookup_topics if t))
    random.shuffle(topics)
    topics = topics[:MAX_TOPICS_TO_SAMPLE]

    records = []
    for topic in topics:
        template = random.choice(POSITIVE_TEMPLATES)
        query = template.format(topic=topic)
        records.append({"query": query, "should_answer": True, "expected_topic": topic})

    for q in NEGATIVE_QUERIES:
        records.append({"query": q, "should_answer": False, "expected_topic": None})

    return records


def sweep(records, score_key, thresholds):
    results = []
    for t in thresholds:
        tp = sum(1 for r in records if r["should_answer"] and r[score_key] >= t)
        fp = sum(1 for r in records if not r["should_answer"] and r[score_key] >= t)
        fn = sum(1 for r in records if r["should_answer"] and r[score_key] < t)
        tn = sum(1 for r in records if not r["should_answer"] and r[score_key] < t)
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        results.append({"threshold": t, "precision": precision, "recall": recall, "f1": f1,
                         "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    return results


def print_table(results, title):
    print(f"\n=== {title} ===")
    print(f"{'thr':>6} {'prec':>6} {'rec':>6} {'f1':>6} {'tp':>3} {'fp':>3} {'fn':>3} {'tn':>3}")
    best = max(results, key=lambda r: r["f1"])
    for r in results:
        marker = "  <-- best F1" if r["threshold"] == best["threshold"] else ""
        print(f"{r['threshold']:6.3f} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} "
              f"{r['tp']:3d} {r['fp']:3d} {r['fn']:3d} {r['tn']:3d}{marker}")
    print(f"\nRecommended {title} threshold: {best['threshold']:.3f} "
          f"(F1={best['f1']:.3f}, precision={best['precision']:.3f}, recall={best['recall']:.3f})")
    return best["threshold"]


def main():
    print("Connecting to vector DB and loading models (embedding + reranker)...")
    client, collection_name = load_data()
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    reranker = Reranker()

    # Pull a sample of topics straight out of the live collection via a
    # cheap scroll, so the eval set matches what's actually indexed.
    sample_points, _ = client.scroll(collection_name=collection_name, limit=2000, with_payload=True)
    topics_seen = [p.payload.get("topic") for p in sample_points]

    records = build_eval_queries(topics_seen)
    print(f"Built {len(records)} weakly-labeled eval queries "
          f"({sum(r['should_answer'] for r in records)} positive / "
          f"{sum(not r['should_answer'] for r in records)} negative).\n")

    for i, r in enumerate(records, start=1):
        candidates = search(r["query"], model, client, collection_name, top_k=RETRIEVAL_TOP_K)
        reranked = reranker.rerank(r["query"], candidates, top_k=FINAL_TOP_K)
        r["score"] = reranked[0]["score"] if reranked else 0.0
        r["rerank_score"] = reranked[0]["rerank_score"] if reranked else -999.0
        print(f"  [{i}/{len(records)}] '{r['query'][:60]}' -> score={r['score']:.3f} "
              f"rerank={r['rerank_score']:.3f} (expected_answer={r['should_answer']})")

    score_values = sorted(r["score"] for r in records)
    rerank_values = sorted(r["rerank_score"] for r in records)
    score_thresholds = sorted(set(round(v, 3) for v in score_values))
    rerank_thresholds = sorted(set(round(v, 3) for v in rerank_values))

    best_score_thr = print_table(sweep(records, "score", score_thresholds), "raw cosine 'score'")
    best_rerank_thr = print_table(sweep(records, "rerank_score", rerank_thresholds), "'rerank_score'")

    print("\n=== ACTION ===")
    print(f"guardrails/confidence.py currently gates on 'rerank_score' first (falls back to 'score').")
    print(f"Set RETRIEVAL_CONFIDENCE_THRESHOLD={best_rerank_thr:.3f} in your .env "
          f"(measured on YOUR data, not a placeholder).")
    print(f"If you switch confidence.py to gate on the raw cosine score instead, "
          f"use {best_score_thr:.3f}.")


if __name__ == "__main__":
    main()
