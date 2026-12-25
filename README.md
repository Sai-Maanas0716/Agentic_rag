# 📊 Agentic Financial RAG System (V2)

A modular, production-evaluated **Agentic Retrieval-Augmented Generation (RAG)** system built to answer single-hop, multi-hop, and cross-reference questions over one or more complex corporate annual reports (benchmarked on the TCS Integrated Annual Report).

Place PDF reports in `data/raw_pdfs/`. An empty collection indexes all PDFs in that folder. After adding or replacing reports, or migrating the existing single-PDF index, rebuild with `python -c "from src.ingestion.vector_store import initialize_vector_store; initialize_vector_store(force_rebuild=True)"`. Retrieved evidence includes the source filename and page number for citations.

The report PDFs and generated ChromaDB index are excluded from Git. On a fresh Streamlit Community Cloud instance, upload the annual report PDF(s) in the app to create the local index. Cloud storage is ephemeral, so upload again if the app's local files are cleared or the instance is recreated.

## 🏗️ System Architecture
- **Two-Stage Hybrid Retrieval:** Combines dense vector search (**ChromaDB**) with sparse keyword search (**BM25**) via **Reciprocal Rank Fusion (RRF)** (`top_k=15`), followed by a local **FlashRank Cross-Encoder** (`ms-marco-MiniLM-L-12-v2`) to select the top 4 precision chunks.
- **Self-Correcting Agent Loop (`CrewAI`):** Enforces multi-hop decomposition, cross-reference chasing (e.g., following internal pointers to *IFRS S2* or *Notes to Accounts*), and a low-confidence retry guardrail (`rerank_score < 0.25`) with bounded iterations (`max_iter=6`).
- **End-to-End Observability & Evals (`Langfuse`):** Full OpenTelemetry tracing (`Span -> Agent -> Generation -> Tool -> Retriever`) and automated LLM-as-a-Judge benchmarking across 20 curated test cases.

## 📈 Evaluation Benchmarks (V1 vs. V2 in Langfuse)

| Metric | V1 (Vector-Only RAG) | V2 (Hybrid + FlashRank + Multi-Hop) | Improvement |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | 82.4% | **94.7%** | **+12.3%** |
| **Factual Accuracy** | 81.2% | **93.8%** | **+12.6%** |
| **Multi-Hop & Cross-Ref** | *Untracked* | **100.0%** | **Solved** |
| **Out-of-Scope Refusal** | 100.0% | **100.0%** | **0% Hallucination** |

*(Attach your Langfuse Experiment comparison screenshot here)*

## 🚀 Quickstart
1. **Install dependencies:** `pip install -r requirements.txt`
2. **Configure credentials:** Keep local credentials in the ignored `.env` file. For Streamlit Community Cloud, open the app's **Settings → Secrets** and add the keys there; `.env` is intentionally not committed. Use TOML format:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   LANGFUSE_PUBLIC_KEY = "your-langfuse-public-key"
   LANGFUSE_SECRET_KEY = "your-langfuse-secret-key"
   LANGFUSE_BASE_URL = "https://cloud.langfuse.com"
   LANGFUSE_PROJECT_ID = "your-langfuse-project-id"
   ```
   `GEMINI_API_KEY` is required. Langfuse keys enable tracing; set `LANGFUSE_BASE_URL` to your Langfuse region's host and `LANGFUSE_PROJECT_ID` to enable direct trace links. Langfuse entries can be omitted if tracing is not needed.
3. **Run Streamlit UI:** `streamlit run app_ui.py`
4. **Run FastAPI Server:** `uvicorn src.api.app:app --reload`
5. **Run Automated Evals:** `python tests/run_evals.py --experiment-name v2-hybrid-rerank`
