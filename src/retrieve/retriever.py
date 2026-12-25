# src/retrieve/retriever.py
from __future__ import annotations

import threading
from pathlib import Path
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from flashrank import Ranker, RerankRequest

from src.config.settings import settings
from src.ingestion.vector_store import vector_store
from src.observability.tracing import get_langfuse_client

_BM25_LOCK = threading.Lock()
_BM25_RETRIEVER: BM25Retriever | None = None
_BM25_DOCUMENT_IDS: tuple[str, ...] | None = None
_RERANKER: Ranker | None = None


def _get_bm25_retriever(vectorstore) -> BM25Retriever:
    """Build and cache a BM25 keyword retriever from existing ChromaDB documents."""
    global _BM25_RETRIEVER, _BM25_DOCUMENT_IDS
    with _BM25_LOCK:
        document_ids = tuple(vectorstore.get(include=[])["ids"])
        if _BM25_RETRIEVER is None or document_ids != _BM25_DOCUMENT_IDS:
            raw_data = vectorstore.get(include=["documents", "metadatas"])
            docs = [
                Document(page_content=text, metadata=meta or {})
                for text, meta in zip(raw_data["documents"], raw_data["metadatas"])
                if text
            ]
            if not docs:
                raise ValueError("Cannot build the BM25 retriever from an empty collection.")
            bm25 = BM25Retriever.from_documents(docs)
            bm25.k = settings.hybrid_candidate_k
            _BM25_RETRIEVER = bm25
            _BM25_DOCUMENT_IDS = document_ids

    return _BM25_RETRIEVER


def _get_reranker() -> Ranker:
    """Cache the FlashRank Cross-Encoder model in memory."""
    global _RERANKER
    if _RERANKER is None:
        _RERANKER = Ranker(model_name=settings.reranker_model_name)
    return _RERANKER


def _reciprocal_rank_fusion(
    vector_docs: list[Document],
    bm25_docs: list[Document],
    k: int = 60,
) -> list[Document]:
    """Combine and deduplicate Vector and BM25 rankings using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for rank, doc in enumerate(vector_docs):
        key = doc.page_content
        doc_map[key] = doc
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    for rank, doc in enumerate(bm25_docs):
        key = doc.page_content
        doc_map[key] = doc
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [doc_map[key] for key in sorted_keys[: settings.hybrid_candidate_k]]


def retrieve_documents(query: str) -> list[Document]:
    """Two-stage retrieval: Hybrid Search (Chroma + BM25) followed by FlashRank Re-ranking."""
    langfuse = get_langfuse_client()

    with langfuse.start_as_current_observation(
        as_type="retriever",
        name="retrieve-company-docs",
        input={
            "query": query,
            "candidate_k": settings.hybrid_candidate_k,
            "rerank_top_n": settings.rerank_top_n,
        },
    ) as obs:
        # Stage 1A: Dense Vector Search (ChromaDB)
        vs = vector_store()
        vector_retriever = vs.as_retriever(
            search_kwargs={"k": settings.hybrid_candidate_k}
        )
        vector_docs = vector_retriever.invoke(query)

        # Stage 1B: Sparse Keyword Search (BM25)
        bm25_retriever = _get_bm25_retriever(vs)
        bm25_docs = bm25_retriever.invoke(query)

        # Fuse & deduplicate candidates
        fused_docs = _reciprocal_rank_fusion(vector_docs, bm25_docs)

        # Stage 2: Cross-Encoder Re-ranking (FlashRank)
        reranker = _get_reranker()
        passages = [
            {"id": idx, "text": doc.page_content, "meta": doc.metadata}
            for idx, doc in enumerate(fused_docs)
        ]
        rerank_request = RerankRequest(query=query, passages=passages)
        reranked_results = reranker.rerank(rerank_request)[: settings.rerank_top_n]

        final_docs: list[Document] = []
        serialized_docs = []
        for item in reranked_results:
            meta = item.get("meta") or {}
            score = round(float(item.get("score", 0.0)), 4)
            meta["rerank_score"] = score
            doc = Document(page_content=item["text"], metadata=meta)
            final_docs.append(doc)
            serialized_docs.append(
                {
                    "page": meta["page"] + 1 if isinstance(meta.get("page"), int) else None,
                    "rerank_score": score,
                    "source_file": meta.get("source_file")
                    or Path(str(meta.get("source", ""))).name
                    or "Unknown",
                    "content": doc.page_content,
                }
            )

        obs.update(
            output={"documents": serialized_docs},
            metadata={
                "pipeline_stage": "v2_hybrid_flashrank",
                "embedding_model": settings.embedding_model_name,
                "reranker_model": settings.reranker_model_name,
                "candidate_pool_size": str(len(fused_docs)),
                "num_docs": str(len(final_docs)),
            },
        )
        return final_docs
