"""Agentic Document Retrieval tool wrapping the existing hybrid ChromaDB + BM25 store."""

from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import settings
from src.rag_classic.chunker import chunk_documents
from src.rag_classic.loader import load_pdf
from src.rag_classic.vector_store import VectorStore

# Lazy singleton so the embedding model is loaded only once per process
_vector_store: VectorStore | None = None


class DocumentSearchInput(BaseModel):
    """Input schema for agentic document retrieval."""

    query: str = Field(
        description="Focused search query about EU sustainable fashion laws, textile waste, or environmental impact."
    )
    top_k: int = Field(
        default=settings.default_top_k,
        ge=1,
        le=10,
        description="Number of most relevant document chunks to retrieve.",
    )
    sources: list[str] | None = Field(
        default=None,
        description="Optional list of specific PDF filenames to filter the search.",
    )
    hybrid: bool = Field(
        default=True,
        description="Use hybrid BM25 + cosine retrieval (True) or dense-only retrieval (False).",
    )


def get_vector_store(auto_index: bool = True) -> VectorStore:
    """Returns a cached VectorStore and indexes any missing PDFs in data/."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(
            persist_dir=str(settings.chroma_dir),
            collection_name=settings.collection_name,
            model_name=settings.embedding_model,
        )

    if auto_index and settings.data_dir.exists():
        known = set(_vector_store.indexed_sources())
        new_pdfs = sorted(
            p for p in settings.data_dir.glob("*.pdf") if p.name not in known
        )
        if new_pdfs:
            pages = [page for pdf in new_pdfs for page in load_pdf(str(pdf))]
            chunks = chunk_documents(
                pages,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            _vector_store.index_chunks(chunks)

    return _vector_store


def extract_unique_citations(chunks: list[dict]) -> list[dict]:
    """Extracts deduplicated (source, page) citation objects from retrieved chunks."""
    seen: set[tuple[str, int]] = set()
    citations: list[dict] = []
    for chunk in chunks:
        key = (chunk["source"], int(chunk["page"]))
        if key not in seen:
            seen.add(key)
            citations.append({
                "source": key[0],
                "page": key[1],
                "label": f"Source: {key[0]}, Page {key[1]}",
            })
    return citations


def format_chunks_for_agent(chunks: list[dict]) -> str:
    """Formats retrieved chunks with explicit source headers for downstream LLM synthesis."""
    if not chunks:
        return "No matching document excerpts were found."

    parts = []
    for idx, c in enumerate(chunks, start=1):
        dense = f"#{c['dense_rank']}" if c.get("dense_rank") else "-"
        bm25 = f"#{c['bm25_rank']}" if c.get("bm25_rank") else "-"
        parts.append(
            f"[Excerpt {idx} | Source: {c['source']} | Page: {c['page']} "
            f"| Cosine: {c['similarity']:.4f} | Dense: {dense} | BM25: {bm25}]\n"
            f"{c['text']}"
        )
    return "\n\n---\n\n".join(parts)


def search_documents(
    query: str,
    top_k: int = settings.default_top_k,
    sources: list[str] | None = None,
    hybrid: bool = True,
    min_similarity: float = settings.min_similarity,
) -> dict[str, Any]:
    """
    Structured retrieval interface for the Document Agent and evaluation scripts.
    Signals whether retrieval is sufficient or requires query reformulation.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return {
            "query": clean_query,
            "chunks": [],
            "count": 0,
            "best_similarity": 0.0,
            "has_enough_context": False,
            "needs_reformulation": True,
            "citations": [],
            "formatted_context": "Empty query provided.",
            "available_sources": [],
            "error": "Query cannot be empty.",
        }

    try:
        store = get_vector_store(auto_index=True)
        available = store.indexed_sources()

        filtered_sources = None
        if sources:
            filtered_sources = [s for s in sources if s in available]
            if not filtered_sources:
                return {
                    "query": clean_query,
                    "chunks": [],
                    "count": 0,
                    "best_similarity": 0.0,
                    "has_enough_context": False,
                    "needs_reformulation": True,
                    "citations": [],
                    "formatted_context": (
                        f"Requested source(s) not found in corpus. Available: {available}"
                    ),
                    "available_sources": available,
                    "error": f"Unknown source filter: {sources}",
                }

        chunks = store.retrieve(
            query=clean_query,
            top_k=top_k,
            sources=filtered_sources,
            hybrid=hybrid,
        )
        best_sim = round(max((c["similarity"] for c in chunks), default=0.0), 4)
        enough = bool(chunks) and best_sim >= min_similarity

        return {
            "query": clean_query,
            "chunks": chunks,
            "count": len(chunks),
            "best_similarity": best_sim,
            "has_enough_context": enough,
            "needs_reformulation": not enough,
            "citations": extract_unique_citations(chunks) if enough else [],
            "formatted_context": format_chunks_for_agent(chunks),
            "available_sources": available,
            "error": None,
        }
    except Exception as exc:
        return {
            "query": clean_query,
            "chunks": [],
            "count": 0,
            "best_similarity": 0.0,
            "has_enough_context": False,
            "needs_reformulation": False,
            "citations": [],
            "formatted_context": f"Document retrieval error: {exc}",
            "available_sources": [],
            "error": str(exc),
        }


@tool("document_search", args_schema=DocumentSearchInput)
def document_search_tool(
    query: str,
    top_k: int = settings.default_top_k,
    sources: list[str] | None = None,
    hybrid: bool = True,
) -> str:
    """Search the EU Sustainable & Slow Fashion PDF corpus (4 official EU documents) using hybrid BM25 + semantic retrieval and return cited excerpts."""
    result = search_documents(query=query, top_k=top_k, sources=sources, hybrid=hybrid)
    if result["error"]:
        return f"STATUS: ERROR\nDETAIL: {result['error']}"

    status = (
        "SUFFICIENT"
        if result["has_enough_context"]
        else "INSUFFICIENT_CONTEXT (try reformulating the query or selecting another source)"
    )
    citation_lines = (
        "\n".join(f"- {c['label']}" for c in result["citations"])
        if result["citations"]
        else "- None (below similarity threshold)"
    )
    return (
        f"STATUS: {status}\n"
        f"BEST_COSINE_SIMILARITY: {result['best_similarity']:.4f}\n"
        f"CHUNKS_RETURNED: {result['count']}\n"
        f"CITATIONS:\n{citation_lines}\n\n"
        f"EXCERPTS:\n{result['formatted_context']}"
    )