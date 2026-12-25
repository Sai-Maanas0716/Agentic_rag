from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from langfuse import propagate_attributes

from src.config.settings import settings
from src.observability.tracing import flush_traces, get_langfuse_client, init_tracing

# Initialize Langfuse and OpenTelemetry instrumentors before importing CrewAI/LLM clients.
init_tracing()

from crewai import Agent, Crew, Task  # noqa: E402
from crewai.tools import tool  # noqa: E402

from src.ingestion.llm_loader import llm  # noqa: E402
from src.ingestion.vector_store import initialize_vector_store  # noqa: E402
from src.retrieve.retriever import retrieve_documents  # noqa: E402

_VECTOR_STORE_LOCK = threading.Lock()
_VECTOR_STORE_READY = False

DEFAULT_REPORT_TASK_DESCRIPTION = """
Analyze the available company annual reports and answer the following:

- How did the company perform financially this year?
- What were the major business highlights?
- What are the key risks?
- What is management's future outlook?
- Mention important financial numbers whenever available.

Use only the information from the provided annual reports.
"""

DEFAULT_REPORT_EXPECTED_OUTPUT = """
A detailed financial report with headings, bullet points,
important financial metrics, business highlights,
major risks, future outlook, and evidence from
the provided annual reports.
"""


def _ensure_vector_store_ready() -> None:
    global _VECTOR_STORE_READY
    if _VECTOR_STORE_READY:
        return
    with _VECTOR_STORE_LOCK:
        if not _VECTOR_STORE_READY:
            initialize_vector_store()
            _VECTOR_STORE_READY = True


# src/agents/rag_agent.py (Update these two functions)

@tool("financial Report Search")
def search_company_docs(query: str) -> str:
    """
    Search the available annual financial reports and return
    the most relevant sections related to the user's query.
    """
    langfuse = get_langfuse_client()
    with langfuse.start_as_current_observation(
        as_type="tool",
        name="search-company-docs",
        input={"query": query},
    ) as tool_obs:
        docs = retrieve_documents(query)
        if not docs:
            result_text = "No relevant information found."
            tool_obs.update(output=result_text, metadata={"num_docs": "0"})
            return result_text

        # Check the top FlashRank rerank_score from retrieve_documents
        top_score = max(float(doc.metadata.get("rerank_score", 0.0)) for doc in docs)
        formatted_chunks = "\n\n".join(
            f"[Source: {doc.metadata.get('source_file') or Path(str(doc.metadata.get('source', ''))).name or 'Unknown'} | "
            f"Page {doc.metadata['page'] + 1 if isinstance(doc.metadata.get('page'), int) else 'Unknown'} | "
            f"Relevance: {doc.metadata.get('rerank_score', 'N/A')}]\n{doc.page_content}"
            for doc in docs
        )

        # Low-Confidence Guardrail: force the agent to rewrite and retry when scores are weak
        if top_score < 0.25:
            result_text = (
                f"[LOW CONFIDENCE RETRIEVAL - Top Score: {top_score:.2f}] "
                f"The retrieved excerpts below only weakly match '{query}'. "
                "Do NOT guess. Rewrite your search query using specific keywords, acronyms, "
                "or synonyms and call 'financial Report Search' again before answering.\n\n"
                f"{formatted_chunks}"
            )
        else:
            result_text = formatted_chunks

        tool_obs.update(
            output=result_text,
            metadata={"num_docs": str(len(docs)), "top_rerank_score": str(top_score)},
        )
        return result_text


def _build_crew(
    task_description: str,
    expected_output: str,
    *,
    verbose: bool = True,
) -> Crew:
    model = llm()

    agent = Agent(
        role="Financial Report Analysis Expert",
        goal="""
        Analyze a company's annual financial report to answer questions,
        explain financial performance, identify risks, summarize key
        sections, and provide evidence-based insights.
        """,
        backstory="""
        You are an experienced financial analyst working across the provided reports.

        Before answering any question, you search the available annual reports,
        including the financial statements, Management Discussion &
        Analysis (MD&A), Notes to Accounts, Risk Factors,
        Corporate Governance, and Auditor's Report.

        RETRIEVAL & MULTI-HOP RULES:
        1. If a question asks about multiple metrics, comparisons, or separate topics,
           break it down and call 'financial Report Search' separately for each part.
        2. If a retrieved chunk references another section, note, table, or report
           (e.g., 'see Note 12' or 'refer to IFRS S2'), you MUST call 'financial Report Search'
           a second time specifically querying for that referenced section before writing your final answer.
        3. If the search tool flags a LOW CONFIDENCE RETRIEVAL, rephrase your query
           with exact acronyms or alternative financial terms and search again.
        4. Never retry the same sub-question more than once.If a second search for the same topic still returns LOW CONFIDENCE,
           move on to the next part of the question or conclude with what you found.
        5. Always cite the source filename and page number (e.g., [TCS_AR_2024.pdf, Page 42]) next to key claims and figures.

        Every answer must be supported by evidence from the provided reports.
        """,
        tools=[search_company_docs],
        llm=model,
        max_iter=6,  # Prevents infinite search loops while allowing 2-3 hops
        verbose=verbose,
    )

    task = Task(
        description=task_description,
        expected_output=expected_output,
        agent=agent,
    )

    return Crew(
        agents=[agent],
        tasks=[task],
        verbose=verbose,
    )


def _run_traced_crew(
    *,
    trace_name: str,
    trace_input: dict[str, Any],
    task_description: str,
    expected_output: str,
    tags: list[str],
    metadata: dict[str, Any] | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
    flush: bool = True,
    verbose: bool = False,
    trace_id_callback: Callable[[str], None] | None = None,
) -> str:
    langfuse = init_tracing()
    _ensure_vector_store_ready()

    merged_metadata: dict[str, str] = {
        "pipeline": "vector_rag_v1",
        "top_k": str(settings.search_kwargs),
        "embedding_model": settings.embedding_model_name,
    }
    if metadata:
        merged_metadata.update({k: str(v)[:195] for k, v in metadata.items()})

    with langfuse.start_as_current_observation(
        as_type="span",
        name=trace_name,
        input=trace_input,
    ) as root_span:
        if trace_id_callback is not None:
            trace_id_callback(root_span.trace_id)
        with propagate_attributes(
            user_id=user_id,
            session_id=session_id,
            tags=tags,
            metadata=merged_metadata,
        ):
            with langfuse.start_as_current_observation(
                as_type="agent",
                name="financial-report-analyst",
                input=trace_input,
                metadata={"role": "Financial Report Analysis Expert"},
            ) as agent_obs:
                crew = _build_crew(
                    task_description=task_description,
                    expected_output=expected_output,
                    verbose=verbose,
                )
                result = crew.kickoff()
                answer = getattr(result, "raw", None) or str(result)
                agent_obs.update(output={"answer": answer})
            root_span.update(output={"answer": answer})

    if flush:
        flush_traces()

    return answer


def run_rag_query(
    question: str,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    flush: bool = True,
    verbose: bool = False,
    trace_id_callback: Callable[[str], None] | None = None,
) -> str:
    """Run the Vector-only RAG agent for a single question with Langfuse tracing."""
    task_description = (
        "Answer the following question using ONLY information from the provided "
        "annual reports retrieved via your search tool. Be concise, accurate, and "
        "include exact figures or names when present. If the provided reports do not "
        "contain the information needed to answer the question, state clearly: "
        '"I cannot answer this based on the provided documents."\n\n'
        f"Question: {question}"
    )
    expected_output = (
        "A concise, evidence-based answer grounded strictly in the provided reports, "
        'or "I cannot answer this based on the provided documents." if out of scope.'
    )
    return _run_traced_crew(
        trace_name="rag-agent-query",
        trace_input={"question": question},
        task_description=task_description,
        expected_output=expected_output,
        tags=tags or ["v1-baseline", "vector-rag"],
        metadata=metadata,
        session_id=session_id,
        user_id=user_id,
        flush=flush,
        verbose=verbose,
        trace_id_callback=trace_id_callback,
    )


def assistant(question: str | None = None) -> str:
    """Run the financial report assistant and print/return the final answer."""
    if question is not None:
        answer = run_rag_query(question, verbose=True)
    else:
        answer = _run_traced_crew(
            trace_name="rag-annual-report-summary",
            trace_input={"task": "annual-report-summary"},
            task_description=DEFAULT_REPORT_TASK_DESCRIPTION,
            expected_output=DEFAULT_REPORT_EXPECTED_OUTPUT,
            tags=["v1-baseline", "vector-rag", "report-summary"],
            verbose=True,
        )

    print("\n" + "=" * 80)
    print("FINAL ANSWER")
    print("=" * 80)
    print(answer)
    return answer
