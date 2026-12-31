"""Real embedding model and PDF index: the evidence for each document question must be retrievable."""

import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from src.eval.dataset import build_benchmark_cases
from src.eval.metrics import check_numeric_recall
from src.tools.document_tool import search_documents

CASES = {c.id: c for c in build_benchmark_cases()}


@pytest.fixture(scope="module", autouse=True)
def model_available():
    probe = search_documents("textile waste")
    if probe["error"]:
        pytest.skip(f"embedding model or index not available offline: {probe['error'][:120]}")


@pytest.mark.parametrize("case_id", ["PDF-1", "PDF-3", "PDF-4", "PDF-5"])
def test_expected_figures_are_retrieved(case_id):
    case = CASES[case_id]
    text = " ".join(c["text"] for c in search_documents(case.question)["chunks"])
    assert check_numeric_recall(text, list(case.expected_numbers)) == 1.0


def test_greenwashing_rule_is_retrieved():
    from src.agents.claim_agent import RULE_PATTERN, RULE_QUERY

    assert any(RULE_PATTERN.search(c["text"]) for c in search_documents(RULE_QUERY)["chunks"])


def test_off_topic_question_is_below_threshold():
    assert not search_documents("Who won the FIFA World Cup in 2022?")["has_enough_context"]
