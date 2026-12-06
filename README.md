<div align="center">

# 🩺 Medical RAG Assistant — مساعد طبي ذكي

**A bilingual (Arabic / English) medical question-answering assistant built on Retrieval-Augmented Generation, with safety guardrails that never depend on an AI.**

[![Live App](https://img.shields.io/badge/🚀_Live_App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://medical-rag-assistant-eg.streamlit.app)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamediibrahim234/RAG-Medical-Assistant/blob/main/notebooks/Medical_RAG_Colab.ipynb)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Qdrant](https://img.shields.io/badge/Vector_DB-Qdrant-DC244C)
![LLM](https://img.shields.io/badge/LLM-Qwen_(Groq)_→_Gemini-8A2BE2)

### 👉 [Try it live: medical-rag-assistant-eg.streamlit.app](https://medical-rag-assistant-eg.streamlit.app)

</div>

---

## ✨ What it does

Ask a health question in Egyptian Arabic, Modern Standard Arabic, or English. You get a natural answer **grounded only in trusted medical sources**, along with the sources it used.

| | |
|---|---|
| 🚨 **Emergency detection** | Chest pain, stroke signs, suicidal thoughts and the like get an instant, fixed "call 123" response. Keyword layer first (no AI, so it can't fail), then an LLM classifier that runs *in parallel* with retrieval. |
| 🧩 **Vagueness guardrail** | "عندي كحة" alone gets a follow-up question (since when? how bad? any other symptoms?) instead of a guess. |
| 🌐 **Query rewriting** | Colloquial Arabic is turned into medical English keywords before the search. |
| 🔎 **Semantic search** | `multilingual-e5-base` embeddings in **Qdrant Cloud**, top-20 candidates. |
| 🎯 **Reranking** | A multilingual cross-encoder keeps the best 5 and removes duplicates. |
| 🛡️ **Confidence gate** | Weak evidence means "I don't have reliable info" instead of a hallucination. Off-topic questions are politely declined. |
| 🧠 **Generation** | Qwen 3.6 on Groq (fast), automatic fallback to Gemini. No dosages, no diagnoses, always a "see a doctor" reminder. |

## 🏗️ Architecture

```
                ┌──────────────────── offline (Colab GPU ⚡) ────────────────────┐
 MedQuAD (NIH) ─┤                                                                │
 Wikipedia     ─┼─► data/raw/*.txt ─► chunks.json ─► e5 embeddings ─► Qdrant Cloud
 Book PDF      ─┘   build_dataset_*    process_       generate_       upload_to_
                                       documents      embeddings      vector_db
                └────────────────────────────────────────────────────────────────┘
                                                                          │
 user ─► Streamlit app ─► 🚨 emergency ─► 🧩 vague? ─► rewrite ─► 🔎 Qdrant ─► 🎯 rerank
                              │ (LLM check in parallel ─────────────────────┘)
                              ▼                                             ▼
                         fixed safety reply            🛡️ confidence ─► 🧠 Qwen / Gemini ─► answer + sources
```

## 📁 Project structure

```
app.py                     Streamlit UI (3D hero, chat, sources panel)
rag_pipeline.py            Guardrails → retrieval → rerank → LLM (Groq → Gemini fallback)
search.py                  Qdrant retrieval
reranker.py                Cross-encoder reranking + dedup
guardrails/                emergency.py · vagueness.py · confidence.py
ui/                        hero.html (three.js scene) · style.css
scripts/                   Offline data pipeline
  build_dataset_from_medquad.py
  build_dataset_from_wikipedia_category.py
  extract_book_pdf.py
  process_documents.py
  generate_embeddings.py    (auto-uses GPU, fp16)
  upload_to_vector_db.py
  evaluate_threshold.py     (calibrates the confidence threshold on your data)
notebooks/
  Medical_RAG_Colab.ipynb   One-click GPU runner for the whole pipeline (+ optional GPU-hosted app)
.streamlit/config.toml     Dark theme + production settings
```

## 🚀 Run it

### Option A — Use the live app
👉 **https://medical-rag-assistant-eg.streamlit.app**

### Option B — Locally
```bash
git clone https://github.com/mohamediibrahim234/RAG-Medical-Assistant.git
cd RAG-Medical-Assistant
cp .env.example .env          # then fill in your keys
pip install -r requirements.txt
streamlit run app.py
```

### Option C — On a Colab GPU (fastest ⚡)
Click [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamediibrahim234/RAG-Medical-Assistant/blob/main/notebooks/Medical_RAG_Colab.ipynb), pick **T4 GPU**, and add your keys in **🔑 Secrets**. Then:
- **Rebuild the knowledge base**: embeddings run 20–40× faster than on a CPU.
- **Run the app itself on the GPU** with a public `trycloudflare.com` link (last cell).

## ☁️ Deploy on Streamlit Community Cloud

1. Go to **https://share.streamlit.io**, then **Create app**, then pick this repo, branch `main`, file `app.py`.
2. **App URL**: `medical-rag-assistant-eg` (this is the link the README points to).
3. **Advanced settings**: Python **3.12**. Paste your secrets:
   ```toml
   QDRANT_URL = "https://xxxx.cloud.qdrant.io"
   QDRANT_API_KEY = "..."
   QDRANT_COLLECTION = "medical_chunks"
   GROQ_API_KEY = "..."
   GOOGLE_API_KEY = "..."
   RETRIEVAL_CONFIDENCE_THRESHOLD = "0.75"
   ```
4. Deploy. The first boot downloads the models (about 2–3 minutes). After that it's cached.

> 🔐 **Secrets never go in git.** `.env` and `.streamlit/secrets.toml` are in `.gitignore`. Only `.env.example` (empty) is committed.

## 🔄 Rebuild the knowledge base (offline pipeline)

```bash
pip install -r requirements-pipeline.txt
git clone --depth 1 https://github.com/abachaa/MedQuAD.git
python scripts/build_dataset_from_medquad.py
python scripts/build_dataset_from_wikipedia_category.py   # slow: ~1 req/sec, resumable
python scripts/extract_book_pdf.py --pdf book.pdf --title "..." --license "..."   # optional
python scripts/process_documents.py
python scripts/generate_embeddings.py                      # use Colab GPU for speed
python scripts/upload_to_vector_db.py
python scripts/evaluate_threshold.py                       # → set RETRIEVAL_CONFIDENCE_THRESHOLD
```
All paths can be overridden with `DATA_DIR`, `MEDQUAD_DIR` and `PDF_PATH` env vars (the Colab notebook points them at Google Drive).

## 📚 Data & licenses

- **MedQuAD**: 47k QA pairs from 12 NIH websites, CC BY 4.0 ([abachaa/MedQuAD](https://github.com/abachaa/MedQuAD))
- **Wikipedia**: medical categories, CC BY-SA 4.0
- **Books**: only ingest books whose license allows it (e.g. OpenStax, CC BY 4.0). Copyrighted encyclopedias shouldn't go into a public deployment.

## ⚠️ Disclaimer

This is an educational project. It **is not a doctor** and does not diagnose or prescribe. In an emergency, call your local emergency number (Egypt: **123**).
