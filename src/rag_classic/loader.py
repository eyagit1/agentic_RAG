"""PDF loading and text cleaning (reused from the Classical RAG project)."""

import os
import re
from pathlib import Path

import pymupdf


def clean_text(text: str) -> str:
    # Re-join words hyphenated across line breaks ("sustain-\nable" -> "sustainable")
    text = re.sub(r"-\n", "", text)
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_pdf(file_path: str) -> list[dict]:
    """Extracts text from one PDF page by page: [{"text", "source", "page"}, ...]."""
    filename = os.path.basename(file_path)
    documents = []

    with pymupdf.open(file_path) as doc:
        for page_num, page in enumerate(doc):
            cleaned = clean_text(page.get_text("text"))
            if cleaned:
                documents.append({
                    "text": cleaned,
                    "source": filename,
                    "page": page_num + 1,
                })

    return documents


def load_pdfs_from_folder(folder_path: str) -> list[dict]:
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    documents = []
    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(".pdf"):
            documents.extend(load_pdf(os.path.join(folder_path, filename)))
    return documents


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent.parent / "data"
    docs = load_pdfs_from_folder(str(data_dir))
    print(f"Total non-empty pages loaded: {len(docs)}")
    if docs:
        print(f"\nSource: {docs[0]['source']} | Page: {docs[0]['page']}")
        print(f"Text preview: {docs[0]['text'][:300]}...")