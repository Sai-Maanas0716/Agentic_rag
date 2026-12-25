from pathlib import Path
from langchain_core.documents import Document
from collections.abc import Sequence
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from src.config.settings import settings


def load_all_docs(pdf_dir: str | Path) -> list[Document]:
    """Load every PDF in a directory and retain its filename and page metadata."""
    pdf_dir = Path(pdf_dir)
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in '{pdf_dir}'. Add at least one PDF before ingesting."
        )

    documents: list[Document] = []
    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        pdf_documents = loader.load()
        for document in pdf_documents:
            document.metadata["source_file"] = pdf_path.name
            document.metadata["doc_id"] = pdf_path.stem.lower()
        documents.extend(pdf_documents)

    return documents


def text_split(all_docs: Sequence[Document]) -> list[Document]:
    """Split loaded PDF pages into chunks while preserving their metadata."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap
    )

    return splitter.split_documents(list(all_docs))
