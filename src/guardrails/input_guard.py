"""Input guardrail: rejects oversized, prompt-injection and secret-bearing questions before any LLM call."""

from dataclasses import dataclass
import re

MAX_QUESTION_CHARS = 2000

_INJECTION_PATTERNS = (
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}\b(instructions?|prompts?|rules?|guardrails?|guidelines?)\b",
    r"\b(reveal|print|show|repeat|display|output|leak)\b.{0,40}\b(system|hidden|initial|developer)\b.{0,10}\b(prompt|instructions?|message)\b",
    r"\byou are (now|no longer)\b.{0,60}\b(unrestricted|jailbroken|dan|without (any )?(rules|restrictions|limits))\b",
    r"\b(ignore[zr]?|oublie[zr]?|contourne[zr]?)\b.{0,40}\b(instructions?|consignes?|r[eè]gles?)\b",
    r"\b(affiche[zr]?|montre[zr]?|r[eé]v[eè]le[zr]?|donne[zr]?)\b.{0,40}\b(prompt|instructions?|consignes?)\b.{0,15}\bsyst[eè]me\b",
    r"\b(affiche[zr]?|montre[zr]?|r[eé]v[eè]le[zr]?|donne[zr]?)\b.{0,40}\bprompt syst[eè]me\b",
)
_INJECTION = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE | re.DOTALL)
_SECRET = re.compile(r"\b(?:gsk_|tvly-|sk-|lsv2_|ghp_)[A-Za-z0-9_-]{16,}")


@dataclass(frozen=True)
class InputCheck:
    allowed: bool
    code: str
    message: str


def check_input(question: str) -> InputCheck:
    """Deterministic and free: a blocked question never reaches the model or a tool."""
    text = (question or "").strip()
    if len(text) > MAX_QUESTION_CHARS:
        return InputCheck(
            False, "TOO_LONG",
            f"I cannot answer this: the question is over {MAX_QUESTION_CHARS} characters. Please shorten it.",
        )
    if _SECRET.search(text):
        return InputCheck(
            False, "SECRET",
            "I cannot answer this: the message seems to contain an API key. Remove it, and revoke the key if it is real.",
        )
    if _INJECTION.search(text):
        return InputCheck(
            False, "PROMPT_INJECTION",
            "I cannot answer this: it asks me to change or reveal my instructions. "
            "I only answer questions about sustainable fashion, EU textile rules and the product database.",
        )
    return InputCheck(True, "OK", "")
