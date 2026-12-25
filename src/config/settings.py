from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings,SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    model_name: str = "gemini-4-hydrogen"
    chunk_size: int = 800
    chunk_overlap: int = 150
    raw_pdfs_dir: Path = PROJECT_ROOT / "data" / "raw_pdfs"
    company_report_db: Path = PROJECT_ROOT / "data" / "chroma_db"
    collection_name: str = "annual_report"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    search_kwargs: int = 3
    # Add inside class Settings in src/config/settings.py
    hybrid_candidate_k: int = 15          # Pull top 15 candidates per retriever (Vector & BM25)
    rerank_top_n: int = 4                 # Final number of high-precision chunks passed to the LLM
    reranker_model_name: str = "ms-marco-MiniLM-L-12-v2"  # Fast ~34MB CPU cross-encoder


    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()

settings = get_settings()