"""Phase 1 smoke test: verify dependencies, paths, Groq LLM, token usage & structured output."""

import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# Ensure project root is on sys.path when executed as `python scripts/verify_setup.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_llm, settings


class RouteSmokeTest(BaseModel):
    """Minimal schema to verify Groq structured outputs work for LangGraph routing."""

    sources: list[Literal["doc", "sql", "web"]] = Field(
        description="Selected information sources needed to answer the question."
    )
    reason: str = Field(description="Brief one-sentence justification.")


def main() -> None:
    print("=== 1. Environment & Paths ===")
    print(f"Python version : {sys.version.split()[0]}")
    print(f"Project root   : {settings.project_root}")
    pdfs = sorted(p.name for p in settings.data_dir.glob("*.pdf"))
    print(f"PDFs in data/  : {len(pdfs)} -> {pdfs}")
    print(f"LLM model      : {settings.llm_model}")
    print(f"Groq key set   : {bool(settings.groq_api_key)}")
    print(f"Web provider   : {settings.web_provider}")

    print("\n=== 2. Core Library Imports ===")
    import chromadb
    import ddgs
    import langchain
    import langgraph
    import pymupdf
    import sqlparse
    import streamlit

    print("All core libraries imported successfully!")

    print("\n=== 3. ChatGroq Basic Call & Token Usage ===")
    basic_llm = get_llm(max_tokens=256)
    msg = basic_llm.invoke("Reply with exactly two words: Setup OK")
    print(f"Response       : {msg.content.strip()}")
    print(f"Usage metadata : {msg.usage_metadata}")

    print("\n=== 4. Structured Output Test (for Orchestrator Routing) ===")
    routing_llm = get_llm(max_tokens=1024)
    structured_llm = routing_llm.with_structured_output(
        RouteSmokeTest,
        method="json_schema",
        include_raw=True,
    )
    test_prompt = (
        "Decide which sources are needed for: "
        "'What does EU law say about textile waste, and how many cotton t-shirts are in our database?' "
        "Choose from doc (EU PDFs), sql (product database), web (recent news)."
    )
    result = structured_llm.invoke(test_prompt)
    raw_msg = result["raw"]
    parsed = result["parsed"]
    parsing_error = result["parsing_error"]

    print(f"Parsed object  : {parsed}")
    print(f"Parsing error  : {parsing_error}")
    print(f"Usage metadata : {raw_msg.usage_metadata}")

    if parsing_error or parsed is None:
        raise RuntimeError(f"Structured output failed: {parsing_error}")

    print("\nPhase 1 verification PASSED.")


if __name__ == "__main__":
    main()