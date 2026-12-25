from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config.settings import settings
from src.ingestion.splitter import load_all_docs, text_split

@lru_cache(maxsize=1)
def _embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model_name
    )


@lru_cache(maxsize=1)
def vector_store() -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=_embedding_model(),
        persist_directory=str(settings.company_report_db),
    )


def initialize_vector_store(*, force_rebuild: bool = False) -> Chroma:
    store = vector_store()
    if force_rebuild:
        store.delete_collection()
        vector_store.cache_clear()
        store = vector_store()

    if store.get(limit=1, include=[])["ids"]:
        return store

    raw_docs = load_all_docs(settings.raw_pdfs_dir)
    chunks = text_split(raw_docs)
    if not chunks:
        raise ValueError(f"No text chunks were created from {settings.raw_pdfs_dir}")

    store.add_documents(chunks)
    return store
