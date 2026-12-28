"""Phase 2 validation: verify Classical RAG modules and the Agentic Document Tool."""

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import settings
from src.rag_classic.chunker import chunk_documents
from src.rag_classic.generator import REFUSAL, generate_answer
from src.rag_classic.loader import load_pdfs_from_folder
from src.tools.document_tool import document_search_tool, get_vector_store, search_documents


def main() -> None:
    print("=== 1. PDF Loading (src/rag_classic/loader.py) ===")
    pages = load_pdfs_from_folder(str(settings.data_dir))
    page_counts = Counter(p["source"] for p in pages)
    for src, cnt in sorted(page_counts.items()):
        print(f"  {src:<42} {cnt:>2} pages")
    print(f"Total non-empty pages: {len(pages)}")

    print("\n=== 2. Chunking (src/rag_classic/chunker.py) ===")
    chunks = chunk_documents(
        pages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunk_counts = Counter(c["source"] for c in chunks)
    for src, cnt in sorted(chunk_counts.items()):
        print(f"  {src:<42} {cnt:>2} chunks")
    print(f"Total chunks created: {len(chunks)}")

    print("\n=== 3. Vector Store Indexing (ChromaDB + BM25) ===")
    store = get_vector_store(auto_index=True)
    dim_fn = getattr(
        store.model,
        "get_embedding_dimension",
        store.model.get_sentence_embedding_dimension,
    )
    print(f"Indexed vectors : {store.collection.count()}")
    print(f"Embedding dim   : {dim_fn()}")
    print(f"Indexed sources : {store.indexed_sources()}")

    print("\n=== 4. Agentic Document Tool — Structured Retrieval ===")
    test_cases = [
        ("Explicit", "How much clothing does each person throw away per year in the EU?", None),
        ("Reformulation", "How do our clothing purchases contribute to global warming?", None),
        ("Source Filter", "What is Extended Producer Responsibility?", ["04_circular_economy_textile_waste.pdf"]),
        ("Out-of-Scope", "Who won the FIFA World Cup in 2022?", None),
    ]
    for label, query, srcs in test_cases:
        res = search_documents(query, top_k=4, sources=srcs)
        print(
            f"  [{label:<13}] count={res['count']} | best_cos={res['best_similarity']:.4f} "
            f"| enough={res['has_enough_context']} | needs_reformulation={res['needs_reformulation']} "
            f"| citations={[c['label'] for c in res['citations']]}"
        )

    print("\n=== 5. LangChain @tool Invocation ===")
    tool_output = document_search_tool.invoke({
        "query": "How much fresh water is needed to make a single cotton t-shirt?",
        "top_k": 2,
    })
    print(tool_output[:550] + ("..." if len(tool_output) > 550 else ""))

    print("\n=== 6. Classical RAG Baseline (System A) Quick Check ===")
    q_in = "How much clothing does each person throw away per year in the EU?"
    a_in = generate_answer(q_in, store.retrieve(q_in, top_k=4))
    print(f"In-scope A  : {a_in}")

    q_out = "Who won the FIFA World Cup in 2022?"
    a_out = generate_answer(q_out, store.retrieve(q_out, top_k=4))
    print(f"Out-scope A : {a_out}")
    assert a_out == REFUSAL, f"Expected exact refusal, got: {a_out}"

    print("\nPhase 2 validation PASSED.")


if __name__ == "__main__":
    main()