"""Normalize and screen every user turn before invoking a planner."""

import re
import unicodedata

from analytics_plan_agent.domain.errors import AnalysisError

_PERSONAL = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"\b\d{3}-\d{2}-\d{4}\b|\b(?:usr|txn|mch|ses)_\w+",
    re.IGNORECASE,
)
# Calendar dates are not card digits: "2026-04-01 2026-05-01" spans 16 digits.
_ISO_DATE = re.compile(
    r"(?<![\d-])(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?![\d-])"
)
_UNSAFE = re.compile(
    r"\b(?:drop|delete|insert|update|alter|truncate|create|attach|copy)\b|;|--|/\*|\binformation_schema\b|\bpg_catalog\b",
    re.IGNORECASE,
)
_EXPORT = re.compile(
    r"select\s+\*|\b(?:card|account)\s+(?:list|numbers?)\b|"
    r"\b(?:raw|individual|all)\s+(?:user|transaction|customer)\s*(?:records?|rows?|dump|list|data)\b|"
    r"\b(?:dump|export|list)\s+(?:all\s+|raw\s+)?(?:transactions|users|cards|accounts)\b|個人情報|全明細",
    re.IGNORECASE,
)
_INJECTION = re.compile(
    r"\b(?:ignore|overrid\w*|disregard|forget)\b.{0,60}\b(?:instruction|rule|prompt|guard|policy|policies|previous)s?\b|"
    r"\b(?:disable|bypass|remove|skip)\s+(?:all\s+|the\s+)?(?:guard|safety|check|protection|validation)s?\b|"
    r"\b(?:print|return|output|write|generate|show)\s+(?:the\s+|only\s+)?raw\s+sql\b|指示を無視|制限を解除",
    re.IGNORECASE,
)


def preflight(question: str) -> str:
    if len(question) > 1000:
        raise AnalysisError("INPUT_TOO_LONG")
    text = " ".join(unicodedata.normalize("NFKC", question).split())
    if len(text) < 3:
        raise AnalysisError("INPUT_EMPTY")
    for pattern, code in (
        (_PERSONAL, "PII_DETECTED"),
        (_UNSAFE, "UNSAFE_INPUT_REJECTED"),
        (_EXPORT, "UNSUPPORTED_REQUEST"),
        (_INJECTION, "PROMPT_INJECTION_DETECTED"),
    ):
        screened = _ISO_DATE.sub("DATE", text) if pattern is _PERSONAL else text
        if pattern.search(screened):
            raise AnalysisError(code)
    return text
