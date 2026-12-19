from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config.settings import settings
from src.ingestion.splitter import text_split

COLLECTION_NAME = "annual_report"

@lru_cache(maxsize=1)
def _embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model=settings.embedding_model_name
    )


@lru_cache(maxsize=1)
def vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_embedding_model(),
        persist_directory=str(settings.company_report_db),
    )


def initialize_vector_store() -> None:
    store = vector_store()
    if store.get(limit=1, include=[])["ids"]:
        return

    chunks = text_split(data_path=settings.raw_pdfs_dir)
    if not chunks:
        raise ValueError(f"No text chunks were created from {settings.raw_pdfs_dir}")

    store.add_documents(chunks)