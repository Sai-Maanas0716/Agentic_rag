from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.agents.rag_agent import run_rag_query, _ensure_vector_store_ready

app = FastAPI(title="Agentic Financial RAG API", version="2.0.0")

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Question about the annual report")
    session_id: str | None = None

class QueryResponse(BaseModel):
    question: str
    answer: str

@app.on_event("startup")
def startup_event():
    _ensure_vector_store_ready()

@app.get("/health")
def health_check():
    return {"status": "ok", "pipeline": "v2_hybrid_flashrank_multihop"}

@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest):
    try:
        answer = run_rag_query(
            question=payload.question,
            session_id=payload.session_id,
            tags=["production-api", "v2-hybrid-rerank"],
        )
        return QueryResponse(question=payload.question, answer=answer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

