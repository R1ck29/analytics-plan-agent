"""Remove direct identifiers from human-readable diagnostic text."""

import re

_SENSITIVE = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"
    r"|\b\d{3}-\d{2}-\d{4}\b|\b(?:USR|MCH|TXN|SES)_\w+"
    r"|\b(?:bearer\s+|sk-|gh[pousr]_)[\w.-]+",
    re.IGNORECASE,
)


def redact(text: str) -> str:
    return _SENSITIVE.sub("[redacted]", text)
