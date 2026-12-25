import os
import time
from pathlib import Path
from urllib.parse import quote

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

st.set_page_config(
    page_title="Agentic Financial RAG",
    page_icon="📊",
    layout="centered",
)

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

try:
    for secret_name in (
        "GEMINI_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_PROJECT_ID",
    ):
        secret_value = st.secrets.get(secret_name)
        if secret_value and not os.getenv(secret_name):
            os.environ[secret_name] = str(secret_value)
except StreamlitSecretNotFoundError:
    pass

st.title("📊 Agentic Financial Report Analyst (V2)")
st.caption(
    "Two-Stage Hybrid Retrieval (ChromaDB + BM25 RRF → FlashRank) "
    "+ Self-Correcting CrewAI Loop"
)

gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not gemini_api_key or gemini_api_key.upper() == "YOUR_API_KEY":
    st.error(
        "Gemini API key is missing. In Streamlit Community Cloud, add "
        "`GEMINI_API_KEY` under App settings → Secrets, then reboot the app."
    )
    st.stop()

langfuse_configured = bool(
    os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
)
if not langfuse_configured:
    st.info(
        "Langfuse tracing is not configured. Add `LANGFUSE_PUBLIC_KEY` and "
        "`LANGFUSE_SECRET_KEY` in App settings → Secrets to enable traces."
    )

from src.agents.rag_agent import _ensure_vector_store_ready, run_rag_query  # noqa: E402
from src.config.settings import settings  # noqa: E402


@st.cache_resource
def init_pipeline() -> bool:
    _ensure_vector_store_ready()
    return True


report_files = (
    sorted(settings.raw_pdfs_dir.glob("*.pdf"))
    if settings.raw_pdfs_dir.is_dir()
    else []
)
if not report_files:
    with st.form("report_upload"):
        uploaded_reports = st.file_uploader(
            "Upload annual report PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )
        submitted = st.form_submit_button("Load reports", type="primary")

    if not submitted:
        st.info("Upload at least one PDF to prepare the report search index.")
        st.stop()
    if not uploaded_reports:
        st.warning("Select at least one PDF before loading reports.")
        st.stop()

    report_names = []
    for uploaded_report in uploaded_reports:
        filename = Path(uploaded_report.name.replace("\\", "/")).name
        if not filename.lower().endswith(".pdf"):
            st.error(f"'{filename}' is not a PDF file.")
            st.stop()
        data = uploaded_report.getbuffer()
        is_pdf = data[:5] == b"%PDF-"
        del data
        if not is_pdf:
            st.error(f"'{filename}' does not contain a valid PDF file.")
            st.stop()
        report_names.append(filename)

    settings.raw_pdfs_dir.mkdir(parents=True, exist_ok=True)
    for uploaded_report, filename in zip(uploaded_reports, report_names):
        with (settings.raw_pdfs_dir / filename).open("wb") as report_file:
            report_file.write(uploaded_report.getbuffer())

with st.spinner("Preparing the report search index..."):
    init_pipeline()

sample_questions = [
    "Where can one find detailed disclosures on TCS's climate risks and opportunities, "
    "and what main section introduces sustainability risks?",
    "What kind of training has TCS provided to its associates to build a future-ready "
    "workforce regarding emerging technologies?",
    "What is TCS's projected stock price target for FY2028? (Out-of-Scope Test)",
]

selected_sample = st.selectbox(
    "Try a benchmark question:",
    ["Custom question..."] + sample_questions,
)
default_question = "" if selected_sample == "Custom question..." else selected_sample
question = st.text_area(
    "Ask a question about the Annual Report:",
    value=default_question,
    height=90,
)

if st.button("Run Agentic RAG", type="primary"):
    if not question.strip():
        st.warning("Enter a question or choose a benchmark question to continue.")
    else:
        with st.spinner("Searching, re-ranking, and verifying cross-references..."):
            start_time = time.perf_counter()
            trace_ids: list[str] = []
            if langfuse_configured:
                answer = run_rag_query(
                    question=question.strip(),
                    tags=["streamlit-ui", "v2-hybrid-rerank"],
                    trace_id_callback=trace_ids.append,
                )
            else:
                answer = run_rag_query(
                    question=question.strip(),
                    tags=["streamlit-ui", "v2-hybrid-rerank"],
                )
            elapsed = time.perf_counter() - start_time

        st.subheader("Answer")
        st.markdown(answer)
        if langfuse_configured:
            st.caption(f"⏱️ End-to-End Latency: {elapsed:.2f}s | Traced via Langfuse")
            langfuse_url = (
                os.getenv("LANGFUSE_BASE_URL")
                or os.getenv("LANGFUSE_HOST")
                or "https://cloud.langfuse.com"
            ).rstrip("/")
            project_id = os.getenv("LANGFUSE_PROJECT_ID")
            if project_id:
                trace_url = (
                    f"{langfuse_url}/project/{quote(project_id, safe='')}"
                    f"/traces/{quote(trace_ids[0], safe='')}"
                )
                st.link_button("Inspect this trace in Langfuse", trace_url)
            else:
                st.link_button("Open Langfuse", langfuse_url)
                st.caption(
                    "Set LANGFUSE_PROJECT_ID to enable a direct link to this query's trace."
                )
        else:
            st.caption(
                f"⏱️ End-to-End Latency: {elapsed:.2f}s | Langfuse tracing disabled"
            )
