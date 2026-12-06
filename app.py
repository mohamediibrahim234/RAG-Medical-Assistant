"""
Streamlit entrypoint for the Medical RAG Assistant.

Run locally:
    streamlit run app.py

Deploy: push to GitHub, then https://share.streamlit.io -> New app -> app.py.
Put real secrets (QDRANT_URL, QDRANT_API_KEY, GROQ_API_KEY, GOOGLE_API_KEY...)
in the app's Settings -> Secrets - never in the repo (see .env.example).
"""

import html
import os
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).parent
EMERGENCY_NUMBER = "123"
COLAB_URL = "https://colab.research.google.com/github/mohamediibrahim234/RAG-Medical-Assistant/blob/main/notebooks/Medical_RAG_Colab.ipynb"
REPO_URL = "https://github.com/mohamediibrahim234/RAG-Medical-Assistant"

st.set_page_config(
    page_title="Medical RAG Assistant · مساعد طبي",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---- Bridge Streamlit Cloud secrets -> os.environ (rag_pipeline reads env vars) ----
try:
    for key, value in st.secrets.items():
        # Always take the current secret (if non-empty): secrets edited in the
        # dashboard must win over stale/empty values from an earlier run.
        if isinstance(value, (str, int, float)) and str(value).strip():
            os.environ[key] = str(value).strip()
except Exception:
    pass  # no secrets.toml locally -> .env is used instead (load_dotenv in rag_pipeline)

st.markdown(f"<style>{(ROOT / 'ui' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def is_arabic(text: str) -> bool:
    return any("؀" <= ch <= "ۿ" for ch in text)


GUARDRAIL_LABELS = {
    "vague": ("🧩 needs more detail", "warn"),
    "low_confidence": ("🔎 low retrieval confidence", "warn"),
    "llm_unavailable": ("⏳ AI service busy", "warn"),
    "no_context": ("📭 no context", "warn"),
    None: ("✅ grounded answer", "ok"),
}


def render_meta(result: dict):
    """Chips (guardrail + latency) and the sources panel under an answer."""
    label, cls = GUARDRAIL_LABELS.get(result.get("guardrail"), ("🛡️ guardrail", "warn"))
    chips = [f'<span class="chip {cls}">{label}</span>']
    total = (result.get("timings") or {}).get("total")
    if total is not None:
        chips.append(f'<span class="chip">⚡ {total:.1f}s</span>')
    if result.get("sources"):
        chips.append(f'<span class="chip">📚 {len(result["sources"])} sources</span>')
    st.markdown(f'<div class="chips-row">{"".join(chips)}</div>', unsafe_allow_html=True)

    if result.get("sources"):
        with st.expander("📚 Sources / المصادر"):
            for s in result["sources"]:
                rr = float(s.get("rerank_score", 0.0))
                pct = max(4, min(100, int(rr * 100))) if 0 <= rr <= 1 else 50
                st.markdown(
                    f'<div class="src"><div class="t">{html.escape(str(s.get("topic") or s["source"]))}</div>'
                    f'<div class="s">{html.escape(str(s.get("snippet", "")))}…</div>'
                    f'<div class="s">file: {html.escape(str(s["source"]))} · similarity {s["score"]} · rerank {s["rerank_score"]}</div>'
                    f'<div class="bar"><span style="width:{pct}%"></span></div></div>',
                    unsafe_allow_html=True,
                )


def render_assistant(result: dict):
    if result.get("emergency"):
        call = "📞 اتصل بالإسعاف" if is_arabic(result["answer"]) else "📞 Call emergency"
        st.markdown(
            f'<div class="emergency">{html.escape(result["answer"])}<br>'
            f'<a class="call-btn" href="tel:{EMERGENCY_NUMBER}">{call} {EMERGENCY_NUMBER}</a></div>',
            unsafe_allow_html=True,
        )
        return
    # dir="rtl" puts Arabic list bullets on the right. The LLM text itself is
    # HTML-escaped, so it can't inject markup - only markdown is interpreted.
    direction = "rtl" if is_arabic(result["answer"]) else "ltr"
    st.markdown(
        f'<div dir="{direction}">\n\n{html.escape(result["answer"], quote=False)}\n\n</div>',
        unsafe_allow_html=True,
    )
    render_meta(result)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🩺 About")
    st.markdown(
        '<div class="side-card"><b>How it works</b><br>'
        "1. 🚨 Emergency check (keywords — instant, no AI)<br>"
        "2. 🧩 Vagueness check<br>"
        "3. 🌐 Arabic → medical English query rewrite<br>"
        "4. 🔎 Vector search in Qdrant (multilingual-e5)<br>"
        "5. 🎯 Cross-encoder reranking<br>"
        "6. 🛡️ Confidence gate<br>"
        "7. 🧠 Answer by Qwen (Groq) → Gemini fallback</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="side-card"><b>Data</b><br>NIH MedQuAD (CC BY 4.0) · Wikipedia medical '
        "categories (CC BY-SA 4.0) · medical reference text</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB_URL})")
    st.markdown(f"[⭐ Source on GitHub]({REPO_URL})")
    if st.button("🧹 New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------ hero
if hasattr(st, "iframe"):  # Streamlit >= 1.52
    st.iframe(ROOT / "ui" / "hero.html", height=340)
else:
    components.html((ROOT / "ui" / "hero.html").read_text(encoding="utf-8"), height=340)

st.markdown(
    """
<div class="feature-grid">
  <div class="feature"><span class="step">01</span><div class="icon">🚨</div><div class="title">Safety first</div>
    <div class="desc">Emergencies detected instantly — no AI in the loop.</div></div>
  <div class="feature"><span class="step">02</span><div class="icon">🔎</div><div class="title">Semantic search</div>
    <div class="desc">Arabic &amp; English questions matched by meaning.</div></div>
  <div class="feature"><span class="step">03</span><div class="icon">🎯</div><div class="title">Reranked evidence</div>
    <div class="desc">Top-20 → best-5 with a cross-encoder.</div></div>
  <div class="feature"><span class="step">04</span><div class="icon">🧠</div><div class="title">Grounded answers</div>
    <div class="desc">Only what the sources support. No dosages, no diagnosis.</div></div>
</div>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ pipeline
@st.cache_resource(show_spinner="🧬 Loading AI models & connecting to the knowledge base (first run ≈ 1 min)…")
def load_pipeline():
    from rag_pipeline import RAGPipeline
    return RAGPipeline()


try:
    pipeline = load_pipeline()
except Exception as e:  # missing secrets / DB unreachable -> friendly message, not a stack trace
    st.error(
        "The assistant couldn't start. If you're the owner, check that QDRANT_URL, QDRANT_API_KEY "
        "and GROQ_API_KEY / GOOGLE_API_KEY are set in Streamlit Secrets (or .env locally)."
    )
    with st.expander("Technical details"):
        st.code(f"{type(e).__name__}: {e}")
    st.stop()

# ------------------------------------------------------------------ chat
if "messages" not in st.session_state:
    st.session_state.messages = []

EXAMPLES = [
    "ما هي أعراض مرض السكري؟",
    "عندي كحة من أسبوع ومعاها سخونية",
    "What causes high blood pressure?",
    "How is asthma treated?",
]
if not st.session_state.messages:
    cols = st.columns(len(EXAMPLES))
    for col, q in zip(cols, EXAMPLES):
        if col.button(q, key=f"ex_{q}"):
            st.session_state.pending = q
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🩺"):
        if msg["role"] == "user":
            st.text(msg["content"])
        else:
            render_assistant(msg["result"])

query = st.chat_input("اكتب سؤالك الطبي هنا… / Ask a medical question…")
if not query and st.session_state.get("pending"):
    query = st.session_state.pop("pending")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑"):
        st.text(query)

    with st.chat_message("assistant", avatar="🩺"):
        with st.spinner("🔎 Searching medical sources & thinking…"):
            try:
                result = pipeline.answer(query)
            except Exception as e:
                result = {
                    "answer": (
                        "حصلت مشكلة مؤقتة، جرب تاني بعد شوية." if is_arabic(query)
                        else "Something went wrong temporarily — please try again."
                    ),
                    "sources": [], "emergency": False, "guardrail": "llm_unavailable",
                }
                import traceback
                print(f"[app] pipeline error: {e!r}", flush=True)
                traceback.print_exc()
                sys.stderr.flush()
        render_assistant(result)

    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})

st.markdown(
    '<div class="disclaimer">⚕️ For information only — not a substitute for a qualified doctor. '
    "للمعلومات فقط — لا يغني عن استشارة الطبيب.</div>",
    unsafe_allow_html=True,
)
