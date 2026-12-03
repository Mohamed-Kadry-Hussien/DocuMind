import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.query import QueryRequest, QueryResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health")
def health_check(request: Request) -> dict:
    retrieval = getattr(request.app.state, "retrieval", None)
    generation = getattr(request.app.state, "generation", None)
    ready = bool(retrieval and retrieval.is_ready and generation and generation.is_ready)

    return {
        "status": "ok" if ready else "degraded",
        "vector_store_loaded": bool(retrieval and retrieval.is_ready),
        "llm_ready": bool(generation and generation.is_ready),
    }


@router.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest, request: Request) -> QueryResponse:
    retrieval = getattr(request.app.state, "retrieval", None)
    generation = getattr(request.app.state, "generation", None)

    if not retrieval or not retrieval.is_ready or not generation or not generation.is_ready:
        raise HTTPException(status_code=503, detail="RAG services are not initialized.")

    try:
        chunks = retrieval.retrieve(payload.question, topic=payload.topic)
        answer, sources = generation.generate(payload.question, chunks)
        return QueryResponse(answer=answer, sources=sources)
    except Exception as exc:
        logger.exception("Failed to process /query")
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {exc}") from exc
