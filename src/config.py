"""Centralized configuration and LLM factory for the Agentic RAG project."""

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import find_dotenv, load_dotenv
from langchain_groq import ChatGroq

# Resolve project root reliably regardless of where Python is invoked
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env with utf-8-sig to safely strip any Windows BOM
load_dotenv(PROJECT_ROOT / ".env", encoding="utf-8-sig", override=True)
if not os.getenv("GROQ_API_KEY"):
    load_dotenv(find_dotenv(usecwd=True), encoding="utf-8-sig", override=True)


@dataclass(frozen=True)
class Settings:
    # Paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    db_path: Path = PROJECT_ROOT / "db" / "fashion_sustainability.db"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # Classical RAG & Document Retriever settings (preserved for fair benchmark)
    collection_name: str = "sustainable_fashion"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 800
    chunk_overlap: int = 150
    default_top_k: int = 4
    min_similarity: float = 0.30

    # LLM settings (Groq)
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_reasoning_effort: str = "low"

    # Agentic workflow & Guardrail limits
    max_iterations: int = 2
    max_sql_retries: int = 2
    max_web_results: int = 5
    max_token_budget: int = 16000

    # API Keys (loaded from environment only)
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")

    @property
    def web_provider(self) -> str:
        return "tavily" if self.tavily_api_key.strip() else "ddgs"


settings = Settings()


def get_llm(
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> ChatGroq:
    """Returns a configured ChatGroq client using environment credentials."""
    if not settings.groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and add your key."
        )

    chosen_model = model or settings.llm_model
    kwargs: dict = {
        "model": chosen_model,
        "temperature": settings.llm_temperature if temperature is None else temperature,
        "max_tokens": settings.llm_max_tokens if max_tokens is None else max_tokens,
        "max_retries": 0,  # retries are handled (and logged) in src/agents/utils.py
        "api_key": settings.groq_api_key,
    }

    # Only pass reasoning_effort to models that support it (e.g., openai/gpt-oss-20b)
    if "gpt-oss" in chosen_model.lower():
        kwargs["reasoning_effort"] = reasoning_effort or settings.llm_reasoning_effort

    return ChatGroq(**kwargs)