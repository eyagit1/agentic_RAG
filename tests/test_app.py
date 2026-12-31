"""Streamlit interface tests with mocked systems."""

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
RPD = "429 rate_limit_exceeded on requests per day (RPD): org_abc123"


def _fake_result(*_, **__):
    return {
        "final_answer": "Hemp scores 9.", "selected_sources": ["sql"], "sub_queries": {"sql": "top"},
        "sql_result": {"status": "ok", "sql": "SELECT 1", "columns": ["m"], "rows": [("Hemp",)],
                       "formatted_table": "| m |"},
        "citations": [{"type": "pdf", "label": "Source: a.pdf, Page 1"}],
        "trace": [{"node": "sql_agent", "status": "ok", "detail": "d"}],
        "eval_history": [{"mode": "llm_judge", "verdict": "pass", "feedback": "OK"}],
        "llm_calls": 3, "total_tokens": 10, "total_latency_ms": 5.0, "errors": [],
    }


def test_app_chat_history_and_clear():
    with patch("src.graph.run_agentic_rag", side_effect=_fake_result) as run:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        app.chat_input[0].set_value("Which material?").run()
        app.chat_input[0].set_value("And its score?").run()
        assert not app.exception
        assert len(app.chat_message) == 4
        history = run.call_args.kwargs["history_messages"]
        assert [m.content for m in history] == ["Which material?", "Hemp scores 9."]
        app.button[0].click().run()
        assert len(app.chat_message) == 0


def test_app_redacts_account_id_on_failure():
    with patch("src.graph.run_agentic_rag", side_effect=RuntimeError(RPD)):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        app.chat_input[0].set_value("hello there").run()
        text = " ".join(m.value for m in app.markdown)
        assert "org_abc123" not in text and "org_***" in text
        assert app.warning


def test_app_single_agent_mode():
    with patch("src.single_agent.run_single_agent", side_effect=_fake_result) as run:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        app.radio[0].set_value("Agentic RAG (single agent)").run()
        app.chat_input[0].set_value("Which material?").run()
        assert not app.exception and run.call_count == 1
