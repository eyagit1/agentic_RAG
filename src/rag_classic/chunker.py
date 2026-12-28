"""Recursive character chunking preserving source and page metadata."""

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[dict]:
    """Splits page documents into overlapping chunks, keeping source and page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for doc in documents:
        for i, text in enumerate(splitter.split_text(doc["text"])):
            chunks.append({
                # Deterministic IDs prevent collisions when new PDFs are added later
                "chunk_id": f"{doc['source']}::p{doc['page']}::{i}",
                "text": text,
                "source": doc["source"],
                "page": doc["page"],
            })

    return chunks


if __name__ == "__main__":
    from loader import load_pdfs_from_folder

    data_dir = Path(__file__).resolve().parent.parent.parent / "data"
    pages = load_pdfs_from_folder(str(data_dir))
    chunks = chunk_documents(pages, chunk_size=800, chunk_overlap=150)

    print(f"Total pages loaded: {len(pages)}")
    print(f"Total chunks created: {len(chunks)}")

    if chunks:
        print(
            f"\nID: {chunks[0]['chunk_id']} | Source: {chunks[0]['source']} | Page: {chunks[0]['page']}"
        )
        print(f"Length: {len(chunks[0]['text'])} characters")
        print(f"Text: {chunks[0]['text']}")